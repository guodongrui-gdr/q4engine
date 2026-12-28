#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace q4::test {

// Standard CTest / Automake exit code indicating that a test was skipped.
inline constexpr int kTestSkipExitCode = 77;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TestSkip : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void check(bool cond,
                  const char* expr,
                  const char* file,
                  int line,
                  std::string_view msg = {}) {
    if (!cond) {
        std::ostringstream oss;
        oss << "FAIL " << file << ":" << line << ": " << expr;
        if (!msg.empty()) {
            oss << " (" << msg << ")";
        }
        throw TestFailure(oss.str());
    }
}

inline void expect_near(double got,
                        double expected,
                        double tol,
                        const char* got_expr,
                        const char* expected_expr,
                        const char* file,
                        int line,
                        std::string_view msg = {}) {
    const bool ok = !std::isnan(got) && !std::isnan(expected) &&
                    std::fabs(got - expected) <= tol;
    if (!ok) {
        std::ostringstream oss;
        oss << "FAIL " << file << ":" << line << ": |" << got_expr << " - " << expected_expr
            << "| <= " << tol << " (got=" << got << ", expected=" << expected
            << ", diff=" << std::fabs(got - expected) << ")";
        if (!msg.empty()) {
            oss << " (" << msg << ")";
        }
        throw TestFailure(oss.str());
    }
}

// POSIX 文件描述符守卫（作用域结束时自动释放，适用于 socket、pipe 与临时 fd）。
class ScopedFd {
public:
    ScopedFd() noexcept = default;
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}

    ~ScopedFd() noexcept { reset(); }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    ScopedFd(ScopedFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }

    int release() noexcept {
        const int old = fd_;
        fd_ = -1;
        return old;
    }

    void reset(int new_fd = -1) noexcept {
        if (fd_ >= 0) {
#if defined(__unix__) || defined(__APPLE__)
            ::close(fd_);
#endif
        }
        fd_ = new_fd;
    }

private:
    int fd_ = -1;
};

// 临时目录守卫（由 mkdtemp() 创建，作用域结束时自动释放并删除目录）。
class ScopedTempDir {
public:
    std::filesystem::path path;

    explicit ScopedTempDir(std::string_view prefix = "q4-test") {
        std::string tmpl = "/tmp/";
        tmpl.append(prefix.data(), prefix.size());
        tmpl.append("-XXXXXX");
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
#if defined(__unix__) || defined(__APPLE__)
        char* created = ::mkdtemp(buf.data());
        if (created == nullptr) {
            throw TestFailure("ScopedTempDir: mkdtemp failed for template: " + tmpl);
        }
        path = created;
#else
        throw TestFailure("ScopedTempDir: unsupported platform");
#endif
    }

    ~ScopedTempDir() noexcept {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    ScopedTempDir(ScopedTempDir&& other) noexcept : path(std::move(other.path)) {
        other.path.clear();
    }

    ScopedTempDir& operator=(ScopedTempDir&& other) noexcept {
        if (this != &other) {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
            path = std::move(other.path);
            other.path.clear();
        }
        return *this;
    }
};

// 临时文件守卫（由 mkstemp() 创建，作用域结束时自动释放并 unlink）。
class ScopedTempFile {
public:
    std::filesystem::path path;

    explicit ScopedTempFile(std::string_view prefix = "q4-tmp") {
        std::string tmpl = "/tmp/";
        tmpl.append(prefix.data(), prefix.size());
        tmpl.append("-XXXXXX");
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
#if defined(__unix__) || defined(__APPLE__)
        const int fd = ::mkstemp(buf.data());
        if (fd < 0) {
            throw TestFailure("ScopedTempFile: mkstemp failed for template: " + tmpl);
        }
        fd_ = fd;
        path = buf.data();
#else
        throw TestFailure("ScopedTempFile: unsupported platform");
#endif
    }

    ~ScopedTempFile() noexcept { cleanup(); }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    ScopedTempFile(ScopedTempFile&& other) noexcept
        : path(std::move(other.path)), fd_(other.fd_) {
        other.path.clear();
        other.fd_ = -1;
    }

    ScopedTempFile& operator=(ScopedTempFile&& other) noexcept {
        if (this != &other) {
            cleanup();
            path = std::move(other.path);
            fd_ = other.fd_;
            other.path.clear();
            other.fd_ = -1;
        }
        return *this;
    }

    int fd() const noexcept { return fd_; }

    void close_fd() noexcept {
        if (fd_ >= 0) {
#if defined(__unix__) || defined(__APPLE__)
            ::close(fd_);
#endif
            fd_ = -1;
        }
    }

    void write_all(std::string_view data) {
        if (fd_ < 0) {
            throw TestFailure("ScopedTempFile::write_all called on closed fd");
        }
#if defined(__unix__) || defined(__APPLE__)
        size_t written = 0;
        while (written < data.size()) {
            const ssize_t n = ::write(fd_, data.data() + written, data.size() - written);
            if (n <= 0) {
                throw TestFailure("ScopedTempFile::write_all failed for " + path.string());
            }
            written += static_cast<size_t>(n);
        }
#else
        (void)data;
        throw TestFailure("ScopedTempFile::write_all: unsupported platform");
#endif
    }

private:
    void cleanup() noexcept {
        close_fd();
        if (!path.empty()) {
#if defined(__unix__) || defined(__APPLE__)
            (void)::unlink(path.c_str());
#else
            std::error_code ec;
            std::filesystem::remove(path, ec);
#endif
            path.clear();
        }
    }

    int fd_ = -1;
};

// Parse `--filter=<substr>` or `--filter <substr>` from argv.
inline std::string parse_filter_arg(int argc, char** argv) {
    constexpr std::string_view kPrefix = "--filter=";
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        const std::string_view arg(argv[i]);
        if (arg.starts_with(kPrefix)) {
            return std::string(arg.substr(kPrefix.size()));
        }
        if (arg == "--filter" && i + 1 < argc && argv[i + 1] != nullptr) {
            return std::string(argv[i + 1]);
        }
    }
    return {};
}

// Collect positional arguments excluding `--filter=<substr>` / `--filter <substr>`.
inline std::vector<std::string> collect_positional_args(int argc, char** argv) {
    constexpr std::string_view kPrefix = "--filter=";
    std::vector<std::string> out;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        const std::string_view arg(argv[i]);
        if (arg.starts_with(kPrefix)) continue;
        if (arg == "--filter") {
            ++i;
            continue;
        }
        out.emplace_back(arg);
    }
    return out;
}

class TestRunner {
public:
    explicit TestRunner(std::string suite_name, std::string filter = {})
        : suite_name_(std::move(suite_name)), filter_(std::move(filter)) {}

    TestRunner(std::string suite_name, int argc, char** argv)
        : suite_name_(std::move(suite_name)), filter_(parse_filter_arg(argc, argv)) {}

    bool matches(std::string_view name) const noexcept {
        return filter_.empty() || name.find(filter_) != std::string_view::npos;
    }

    void add(std::string name, std::function<void()> fn) {
        cases_.emplace_back(std::move(name), std::move(fn));
    }

    bool run(std::string_view name, const std::function<void()>& fn) {
        if (!matches(name)) {
            return true;
        }
        try {
            fn();
            ++passed_;
            return true;
        } catch (const TestSkip& e) {
            ++skipped_;
            std::cout << "[SKIP] " << name;
            if (e.what() != nullptr && e.what()[0] != '\0') {
                std::cout << " (" << e.what() << ")";
            }
            std::cout << "\n";
            return true;
        } catch (const std::exception& e) {
            ++failed_;
            std::cerr << "[FAIL] " << name << ": " << e.what() << "\n";
            return false;
        } catch (...) {
            ++failed_;
            std::cerr << "[FAIL] " << name << ": unknown exception\n";
            return false;
        }
    }

    int run_all() {
        for (const auto& [name, fn] : cases_) {
            (void)run(name, fn);
        }
        return finish();
    }

    int finish() const {
        if (failed_ > 0) {
            std::cerr << suite_name_ << ": FAIL (" << passed_ << " passed, " << skipped_
                      << " skipped, " << failed_ << " failed)\n";
            return 1;
        }
        if (passed_ == 0 && skipped_ > 0) {
            std::cout << suite_name_ << ": SKIP (" << skipped_ << " skipped)\n";
            return kTestSkipExitCode;
        }
        std::cout << suite_name_ << ": PASS (" << passed_ << " passed";
        if (skipped_ > 0) {
            std::cout << ", " << skipped_ << " skipped";
        }
        std::cout << ")\n";
        return 0;
    }

    size_t passed() const noexcept { return passed_; }
    size_t skipped() const noexcept { return skipped_; }
    size_t failed() const noexcept { return failed_; }
    const std::string& filter() const noexcept { return filter_; }

private:
    std::string suite_name_;
    std::string filter_;
    std::vector<std::pair<std::string, std::function<void()>>> cases_;
    size_t passed_ = 0;
    size_t skipped_ = 0;
    size_t failed_ = 0;
};

} // namespace q4::test

#define Q4_TEST_CHECK(cond) \
    ::q4::test::check(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

#define Q4_TEST_CHECK_MSG(cond, msg) \
    ::q4::test::check(static_cast<bool>(cond), #cond, __FILE__, __LINE__, (msg))

#define Q4_TEST_EXPECT_NEAR(a, b, tol)                                             \
    ::q4::test::expect_near(static_cast<double>(a), static_cast<double>(b),        \
                            static_cast<double>(tol), #a, #b, __FILE__, __LINE__)

#define Q4_TEST_EXPECT_NEAR_MSG(a, b, tol, msg)                                    \
    ::q4::test::expect_near(static_cast<double>(a), static_cast<double>(b),        \
                            static_cast<double>(tol), #a, #b, __FILE__, __LINE__,  \
                            (msg))
