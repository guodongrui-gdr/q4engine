"""Copy the production web bundle only into the wheel build directory."""

from pathlib import Path
from shutil import copytree, rmtree

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildConsole(build_py):
    def run(self) -> None:
        super().run()
        dist = Path(__file__).parent / "web" / "dist"
        if not (dist / "index.html").is_file():
            raise RuntimeError("Build console/web with npm ci and npm run build first")
        dest = Path(self.build_lib) / "q4engine_console" / "static"
        if dest.exists():
            rmtree(dest)
        copytree(dist, dest)


setup(cmdclass={"build_py": BuildConsole})
