#include "engine/tokenizer/tokenizer.hpp"
#include "engine/core/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace q4::engine {

namespace {

// ============================================================================
// Exact Unicode 16.0.0 character classification for Qwen4 pre-tokenization
// Verified 0 mismatches across all 1,112,062 scalar values against HF tokenizers 0.22.2
// regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// ============================================================================

enum CharClass : uint8_t {
    CC_OTHER = 0,
    CC_LM = 1,  // \p{L} | \p{M}
    CC_N = 2,   // \p{N}
    CC_WS = 3,  // \s excluding \r and \n
    CC_RN = 4,  // \r or \n
};

struct CodepointRange {
    uint32_t lo;
    uint32_t hi;
};

// Unicode 16.0.0 (\p{L} | \p{M}) for cp >= 0x80 (744 ranges)
static constexpr CodepointRange kUnicodeLmRanges[] = {
    {0x00AAu, 0x00AAu}, {0x00B5u, 0x00B5u}, {0x00BAu, 0x00BAu}, {0x00C0u, 0x00D6u},
    {0x00D8u, 0x00F6u}, {0x00F8u, 0x02C1u}, {0x02C6u, 0x02D1u}, {0x02E0u, 0x02E4u},
    {0x02ECu, 0x02ECu}, {0x02EEu, 0x02EEu}, {0x0300u, 0x0374u}, {0x0376u, 0x0377u},
    {0x037Au, 0x037Du}, {0x037Fu, 0x037Fu}, {0x0386u, 0x0386u}, {0x0388u, 0x038Au},
    {0x038Cu, 0x038Cu}, {0x038Eu, 0x03A1u}, {0x03A3u, 0x03F5u}, {0x03F7u, 0x0481u},
    {0x0483u, 0x052Fu}, {0x0531u, 0x0556u}, {0x0559u, 0x0559u}, {0x0560u, 0x0588u},
    {0x0591u, 0x05BDu}, {0x05BFu, 0x05BFu}, {0x05C1u, 0x05C2u}, {0x05C4u, 0x05C5u},
    {0x05C7u, 0x05C7u}, {0x05D0u, 0x05EAu}, {0x05EFu, 0x05F2u}, {0x0610u, 0x061Au},
    {0x0620u, 0x065Fu}, {0x066Eu, 0x06D3u}, {0x06D5u, 0x06DCu}, {0x06DFu, 0x06E8u},
    {0x06EAu, 0x06EFu}, {0x06FAu, 0x06FCu}, {0x06FFu, 0x06FFu}, {0x0710u, 0x074Au},
    {0x074Du, 0x07B1u}, {0x07CAu, 0x07F5u}, {0x07FAu, 0x07FAu}, {0x07FDu, 0x07FDu},
    {0x0800u, 0x082Du}, {0x0840u, 0x085Bu}, {0x0860u, 0x086Au}, {0x0870u, 0x0887u},
    {0x0889u, 0x088Eu}, {0x0897u, 0x08E1u}, {0x08E3u, 0x0963u}, {0x0971u, 0x0983u},
    {0x0985u, 0x098Cu}, {0x098Fu, 0x0990u}, {0x0993u, 0x09A8u}, {0x09AAu, 0x09B0u},
    {0x09B2u, 0x09B2u}, {0x09B6u, 0x09B9u}, {0x09BCu, 0x09C4u}, {0x09C7u, 0x09C8u},
    {0x09CBu, 0x09CEu}, {0x09D7u, 0x09D7u}, {0x09DCu, 0x09DDu}, {0x09DFu, 0x09E3u},
    {0x09F0u, 0x09F1u}, {0x09FCu, 0x09FCu}, {0x09FEu, 0x09FEu}, {0x0A01u, 0x0A03u},
    {0x0A05u, 0x0A0Au}, {0x0A0Fu, 0x0A10u}, {0x0A13u, 0x0A28u}, {0x0A2Au, 0x0A30u},
    {0x0A32u, 0x0A33u}, {0x0A35u, 0x0A36u}, {0x0A38u, 0x0A39u}, {0x0A3Cu, 0x0A3Cu},
    {0x0A3Eu, 0x0A42u}, {0x0A47u, 0x0A48u}, {0x0A4Bu, 0x0A4Du}, {0x0A51u, 0x0A51u},
    {0x0A59u, 0x0A5Cu}, {0x0A5Eu, 0x0A5Eu}, {0x0A70u, 0x0A75u}, {0x0A81u, 0x0A83u},
    {0x0A85u, 0x0A8Du}, {0x0A8Fu, 0x0A91u}, {0x0A93u, 0x0AA8u}, {0x0AAAu, 0x0AB0u},
    {0x0AB2u, 0x0AB3u}, {0x0AB5u, 0x0AB9u}, {0x0ABCu, 0x0AC5u}, {0x0AC7u, 0x0AC9u},
    {0x0ACBu, 0x0ACDu}, {0x0AD0u, 0x0AD0u}, {0x0AE0u, 0x0AE3u}, {0x0AF9u, 0x0AFFu},
    {0x0B01u, 0x0B03u}, {0x0B05u, 0x0B0Cu}, {0x0B0Fu, 0x0B10u}, {0x0B13u, 0x0B28u},
    {0x0B2Au, 0x0B30u}, {0x0B32u, 0x0B33u}, {0x0B35u, 0x0B39u}, {0x0B3Cu, 0x0B44u},
    {0x0B47u, 0x0B48u}, {0x0B4Bu, 0x0B4Du}, {0x0B55u, 0x0B57u}, {0x0B5Cu, 0x0B5Du},
    {0x0B5Fu, 0x0B63u}, {0x0B71u, 0x0B71u}, {0x0B82u, 0x0B83u}, {0x0B85u, 0x0B8Au},
    {0x0B8Eu, 0x0B90u}, {0x0B92u, 0x0B95u}, {0x0B99u, 0x0B9Au}, {0x0B9Cu, 0x0B9Cu},
    {0x0B9Eu, 0x0B9Fu}, {0x0BA3u, 0x0BA4u}, {0x0BA8u, 0x0BAAu}, {0x0BAEu, 0x0BB9u},
    {0x0BBEu, 0x0BC2u}, {0x0BC6u, 0x0BC8u}, {0x0BCAu, 0x0BCDu}, {0x0BD0u, 0x0BD0u},
    {0x0BD7u, 0x0BD7u}, {0x0C00u, 0x0C0Cu}, {0x0C0Eu, 0x0C10u}, {0x0C12u, 0x0C28u},
    {0x0C2Au, 0x0C39u}, {0x0C3Cu, 0x0C44u}, {0x0C46u, 0x0C48u}, {0x0C4Au, 0x0C4Du},
    {0x0C55u, 0x0C56u}, {0x0C58u, 0x0C5Au}, {0x0C5Du, 0x0C5Du}, {0x0C60u, 0x0C63u},
    {0x0C80u, 0x0C83u}, {0x0C85u, 0x0C8Cu}, {0x0C8Eu, 0x0C90u}, {0x0C92u, 0x0CA8u},
    {0x0CAAu, 0x0CB3u}, {0x0CB5u, 0x0CB9u}, {0x0CBCu, 0x0CC4u}, {0x0CC6u, 0x0CC8u},
    {0x0CCAu, 0x0CCDu}, {0x0CD5u, 0x0CD6u}, {0x0CDDu, 0x0CDEu}, {0x0CE0u, 0x0CE3u},
    {0x0CF1u, 0x0CF3u}, {0x0D00u, 0x0D0Cu}, {0x0D0Eu, 0x0D10u}, {0x0D12u, 0x0D44u},
    {0x0D46u, 0x0D48u}, {0x0D4Au, 0x0D4Eu}, {0x0D54u, 0x0D57u}, {0x0D5Fu, 0x0D63u},
    {0x0D7Au, 0x0D7Fu}, {0x0D81u, 0x0D83u}, {0x0D85u, 0x0D96u}, {0x0D9Au, 0x0DB1u},
    {0x0DB3u, 0x0DBBu}, {0x0DBDu, 0x0DBDu}, {0x0DC0u, 0x0DC6u}, {0x0DCAu, 0x0DCAu},
    {0x0DCFu, 0x0DD4u}, {0x0DD6u, 0x0DD6u}, {0x0DD8u, 0x0DDFu}, {0x0DF2u, 0x0DF3u},
    {0x0E01u, 0x0E3Au}, {0x0E40u, 0x0E4Eu}, {0x0E81u, 0x0E82u}, {0x0E84u, 0x0E84u},
    {0x0E86u, 0x0E8Au}, {0x0E8Cu, 0x0EA3u}, {0x0EA5u, 0x0EA5u}, {0x0EA7u, 0x0EBDu},
    {0x0EC0u, 0x0EC4u}, {0x0EC6u, 0x0EC6u}, {0x0EC8u, 0x0ECEu}, {0x0EDCu, 0x0EDFu},
    {0x0F00u, 0x0F00u}, {0x0F18u, 0x0F19u}, {0x0F35u, 0x0F35u}, {0x0F37u, 0x0F37u},
    {0x0F39u, 0x0F39u}, {0x0F3Eu, 0x0F47u}, {0x0F49u, 0x0F6Cu}, {0x0F71u, 0x0F84u},
    {0x0F86u, 0x0F97u}, {0x0F99u, 0x0FBCu}, {0x0FC6u, 0x0FC6u}, {0x1000u, 0x103Fu},
    {0x1050u, 0x108Fu}, {0x109Au, 0x109Du}, {0x10A0u, 0x10C5u}, {0x10C7u, 0x10C7u},
    {0x10CDu, 0x10CDu}, {0x10D0u, 0x10FAu}, {0x10FCu, 0x1248u}, {0x124Au, 0x124Du},
    {0x1250u, 0x1256u}, {0x1258u, 0x1258u}, {0x125Au, 0x125Du}, {0x1260u, 0x1288u},
    {0x128Au, 0x128Du}, {0x1290u, 0x12B0u}, {0x12B2u, 0x12B5u}, {0x12B8u, 0x12BEu},
    {0x12C0u, 0x12C0u}, {0x12C2u, 0x12C5u}, {0x12C8u, 0x12D6u}, {0x12D8u, 0x1310u},
    {0x1312u, 0x1315u}, {0x1318u, 0x135Au}, {0x135Du, 0x135Fu}, {0x1380u, 0x138Fu},
    {0x13A0u, 0x13F5u}, {0x13F8u, 0x13FDu}, {0x1401u, 0x166Cu}, {0x166Fu, 0x167Fu},
    {0x1681u, 0x169Au}, {0x16A0u, 0x16EAu}, {0x16F1u, 0x16F8u}, {0x1700u, 0x1715u},
    {0x171Fu, 0x1734u}, {0x1740u, 0x1753u}, {0x1760u, 0x176Cu}, {0x176Eu, 0x1770u},
    {0x1772u, 0x1773u}, {0x1780u, 0x17D3u}, {0x17D7u, 0x17D7u}, {0x17DCu, 0x17DDu},
    {0x180Bu, 0x180Du}, {0x180Fu, 0x180Fu}, {0x1820u, 0x1878u}, {0x1880u, 0x18AAu},
    {0x18B0u, 0x18F5u}, {0x1900u, 0x191Eu}, {0x1920u, 0x192Bu}, {0x1930u, 0x193Bu},
    {0x1950u, 0x196Du}, {0x1970u, 0x1974u}, {0x1980u, 0x19ABu}, {0x19B0u, 0x19C9u},
    {0x1A00u, 0x1A1Bu}, {0x1A20u, 0x1A5Eu}, {0x1A60u, 0x1A7Cu}, {0x1A7Fu, 0x1A7Fu},
    {0x1AA7u, 0x1AA7u}, {0x1AB0u, 0x1ACEu}, {0x1B00u, 0x1B4Cu}, {0x1B6Bu, 0x1B73u},
    {0x1B80u, 0x1BAFu}, {0x1BBAu, 0x1BF3u}, {0x1C00u, 0x1C37u}, {0x1C4Du, 0x1C4Fu},
    {0x1C5Au, 0x1C7Du}, {0x1C80u, 0x1C8Au}, {0x1C90u, 0x1CBAu}, {0x1CBDu, 0x1CBFu},
    {0x1CD0u, 0x1CD2u}, {0x1CD4u, 0x1CFAu}, {0x1D00u, 0x1F15u}, {0x1F18u, 0x1F1Du},
    {0x1F20u, 0x1F45u}, {0x1F48u, 0x1F4Du}, {0x1F50u, 0x1F57u}, {0x1F59u, 0x1F59u},
    {0x1F5Bu, 0x1F5Bu}, {0x1F5Du, 0x1F5Du}, {0x1F5Fu, 0x1F7Du}, {0x1F80u, 0x1FB4u},
    {0x1FB6u, 0x1FBCu}, {0x1FBEu, 0x1FBEu}, {0x1FC2u, 0x1FC4u}, {0x1FC6u, 0x1FCCu},
    {0x1FD0u, 0x1FD3u}, {0x1FD6u, 0x1FDBu}, {0x1FE0u, 0x1FECu}, {0x1FF2u, 0x1FF4u},
    {0x1FF6u, 0x1FFCu}, {0x2071u, 0x2071u}, {0x207Fu, 0x207Fu}, {0x2090u, 0x209Cu},
    {0x20D0u, 0x20F0u}, {0x2102u, 0x2102u}, {0x2107u, 0x2107u}, {0x210Au, 0x2113u},
    {0x2115u, 0x2115u}, {0x2119u, 0x211Du}, {0x2124u, 0x2124u}, {0x2126u, 0x2126u},
    {0x2128u, 0x2128u}, {0x212Au, 0x212Du}, {0x212Fu, 0x2139u}, {0x213Cu, 0x213Fu},
    {0x2145u, 0x2149u}, {0x214Eu, 0x214Eu}, {0x2183u, 0x2184u}, {0x2C00u, 0x2CE4u},
    {0x2CEBu, 0x2CF3u}, {0x2D00u, 0x2D25u}, {0x2D27u, 0x2D27u}, {0x2D2Du, 0x2D2Du},
    {0x2D30u, 0x2D67u}, {0x2D6Fu, 0x2D6Fu}, {0x2D7Fu, 0x2D96u}, {0x2DA0u, 0x2DA6u},
    {0x2DA8u, 0x2DAEu}, {0x2DB0u, 0x2DB6u}, {0x2DB8u, 0x2DBEu}, {0x2DC0u, 0x2DC6u},
    {0x2DC8u, 0x2DCEu}, {0x2DD0u, 0x2DD6u}, {0x2DD8u, 0x2DDEu}, {0x2DE0u, 0x2DFFu},
    {0x2E2Fu, 0x2E2Fu}, {0x3005u, 0x3006u}, {0x302Au, 0x302Fu}, {0x3031u, 0x3035u},
    {0x303Bu, 0x303Cu}, {0x3041u, 0x3096u}, {0x3099u, 0x309Au}, {0x309Du, 0x309Fu},
    {0x30A1u, 0x30FAu}, {0x30FCu, 0x30FFu}, {0x3105u, 0x312Fu}, {0x3131u, 0x318Eu},
    {0x31A0u, 0x31BFu}, {0x31F0u, 0x31FFu}, {0x3400u, 0x4DBFu}, {0x4E00u, 0xA48Cu},
    {0xA4D0u, 0xA4FDu}, {0xA500u, 0xA60Cu}, {0xA610u, 0xA61Fu}, {0xA62Au, 0xA62Bu},
    {0xA640u, 0xA672u}, {0xA674u, 0xA67Du}, {0xA67Fu, 0xA6E5u}, {0xA6F0u, 0xA6F1u},
    {0xA717u, 0xA71Fu}, {0xA722u, 0xA788u}, {0xA78Bu, 0xA7CDu}, {0xA7D0u, 0xA7D1u},
    {0xA7D3u, 0xA7D3u}, {0xA7D5u, 0xA7DCu}, {0xA7F2u, 0xA827u}, {0xA82Cu, 0xA82Cu},
    {0xA840u, 0xA873u}, {0xA880u, 0xA8C5u}, {0xA8E0u, 0xA8F7u}, {0xA8FBu, 0xA8FBu},
    {0xA8FDu, 0xA8FFu}, {0xA90Au, 0xA92Du}, {0xA930u, 0xA953u}, {0xA960u, 0xA97Cu},
    {0xA980u, 0xA9C0u}, {0xA9CFu, 0xA9CFu}, {0xA9E0u, 0xA9EFu}, {0xA9FAu, 0xA9FEu},
    {0xAA00u, 0xAA36u}, {0xAA40u, 0xAA4Du}, {0xAA60u, 0xAA76u}, {0xAA7Au, 0xAAC2u},
    {0xAADBu, 0xAADDu}, {0xAAE0u, 0xAAEFu}, {0xAAF2u, 0xAAF6u}, {0xAB01u, 0xAB06u},
    {0xAB09u, 0xAB0Eu}, {0xAB11u, 0xAB16u}, {0xAB20u, 0xAB26u}, {0xAB28u, 0xAB2Eu},
    {0xAB30u, 0xAB5Au}, {0xAB5Cu, 0xAB69u}, {0xAB70u, 0xABEAu}, {0xABECu, 0xABEDu},
    {0xAC00u, 0xD7A3u}, {0xD7B0u, 0xD7C6u}, {0xD7CBu, 0xD7FBu}, {0xF900u, 0xFA6Du},
    {0xFA70u, 0xFAD9u}, {0xFB00u, 0xFB06u}, {0xFB13u, 0xFB17u}, {0xFB1Du, 0xFB28u},
    {0xFB2Au, 0xFB36u}, {0xFB38u, 0xFB3Cu}, {0xFB3Eu, 0xFB3Eu}, {0xFB40u, 0xFB41u},
    {0xFB43u, 0xFB44u}, {0xFB46u, 0xFBB1u}, {0xFBD3u, 0xFD3Du}, {0xFD50u, 0xFD8Fu},
    {0xFD92u, 0xFDC7u}, {0xFDF0u, 0xFDFBu}, {0xFE00u, 0xFE0Fu}, {0xFE20u, 0xFE2Fu},
    {0xFE70u, 0xFE74u}, {0xFE76u, 0xFEFCu}, {0xFF21u, 0xFF3Au}, {0xFF41u, 0xFF5Au},
    {0xFF66u, 0xFFBEu}, {0xFFC2u, 0xFFC7u}, {0xFFCAu, 0xFFCFu}, {0xFFD2u, 0xFFD7u},
    {0xFFDAu, 0xFFDCu}, {0x10000u, 0x1000Bu}, {0x1000Du, 0x10026u}, {0x10028u, 0x1003Au},
    {0x1003Cu, 0x1003Du}, {0x1003Fu, 0x1004Du}, {0x10050u, 0x1005Du}, {0x10080u, 0x100FAu},
    {0x101FDu, 0x101FDu}, {0x10280u, 0x1029Cu}, {0x102A0u, 0x102D0u}, {0x102E0u, 0x102E0u},
    {0x10300u, 0x1031Fu}, {0x1032Du, 0x10340u}, {0x10342u, 0x10349u}, {0x10350u, 0x1037Au},
    {0x10380u, 0x1039Du}, {0x103A0u, 0x103C3u}, {0x103C8u, 0x103CFu}, {0x10400u, 0x1049Du},
    {0x104B0u, 0x104D3u}, {0x104D8u, 0x104FBu}, {0x10500u, 0x10527u}, {0x10530u, 0x10563u},
    {0x10570u, 0x1057Au}, {0x1057Cu, 0x1058Au}, {0x1058Cu, 0x10592u}, {0x10594u, 0x10595u},
    {0x10597u, 0x105A1u}, {0x105A3u, 0x105B1u}, {0x105B3u, 0x105B9u}, {0x105BBu, 0x105BCu},
    {0x105C0u, 0x105F3u}, {0x10600u, 0x10736u}, {0x10740u, 0x10755u}, {0x10760u, 0x10767u},
    {0x10780u, 0x10785u}, {0x10787u, 0x107B0u}, {0x107B2u, 0x107BAu}, {0x10800u, 0x10805u},
    {0x10808u, 0x10808u}, {0x1080Au, 0x10835u}, {0x10837u, 0x10838u}, {0x1083Cu, 0x1083Cu},
    {0x1083Fu, 0x10855u}, {0x10860u, 0x10876u}, {0x10880u, 0x1089Eu}, {0x108E0u, 0x108F2u},
    {0x108F4u, 0x108F5u}, {0x10900u, 0x10915u}, {0x10920u, 0x10939u}, {0x10980u, 0x109B7u},
    {0x109BEu, 0x109BFu}, {0x10A00u, 0x10A03u}, {0x10A05u, 0x10A06u}, {0x10A0Cu, 0x10A13u},
    {0x10A15u, 0x10A17u}, {0x10A19u, 0x10A35u}, {0x10A38u, 0x10A3Au}, {0x10A3Fu, 0x10A3Fu},
    {0x10A60u, 0x10A7Cu}, {0x10A80u, 0x10A9Cu}, {0x10AC0u, 0x10AC7u}, {0x10AC9u, 0x10AE6u},
    {0x10B00u, 0x10B35u}, {0x10B40u, 0x10B55u}, {0x10B60u, 0x10B72u}, {0x10B80u, 0x10B91u},
    {0x10C00u, 0x10C48u}, {0x10C80u, 0x10CB2u}, {0x10CC0u, 0x10CF2u}, {0x10D00u, 0x10D27u},
    {0x10D4Au, 0x10D65u}, {0x10D69u, 0x10D6Du}, {0x10D6Fu, 0x10D85u}, {0x10E80u, 0x10EA9u},
    {0x10EABu, 0x10EACu}, {0x10EB0u, 0x10EB1u}, {0x10EC2u, 0x10EC4u}, {0x10EFCu, 0x10F1Cu},
    {0x10F27u, 0x10F27u}, {0x10F30u, 0x10F50u}, {0x10F70u, 0x10F85u}, {0x10FB0u, 0x10FC4u},
    {0x10FE0u, 0x10FF6u}, {0x11000u, 0x11046u}, {0x11070u, 0x11075u}, {0x1107Fu, 0x110BAu},
    {0x110C2u, 0x110C2u}, {0x110D0u, 0x110E8u}, {0x11100u, 0x11134u}, {0x11144u, 0x11147u},
    {0x11150u, 0x11173u}, {0x11176u, 0x11176u}, {0x11180u, 0x111C4u}, {0x111C9u, 0x111CCu},
    {0x111CEu, 0x111CFu}, {0x111DAu, 0x111DAu}, {0x111DCu, 0x111DCu}, {0x11200u, 0x11211u},
    {0x11213u, 0x11237u}, {0x1123Eu, 0x11241u}, {0x11280u, 0x11286u}, {0x11288u, 0x11288u},
    {0x1128Au, 0x1128Du}, {0x1128Fu, 0x1129Du}, {0x1129Fu, 0x112A8u}, {0x112B0u, 0x112EAu},
    {0x11300u, 0x11303u}, {0x11305u, 0x1130Cu}, {0x1130Fu, 0x11310u}, {0x11313u, 0x11328u},
    {0x1132Au, 0x11330u}, {0x11332u, 0x11333u}, {0x11335u, 0x11339u}, {0x1133Bu, 0x11344u},
    {0x11347u, 0x11348u}, {0x1134Bu, 0x1134Du}, {0x11350u, 0x11350u}, {0x11357u, 0x11357u},
    {0x1135Du, 0x11363u}, {0x11366u, 0x1136Cu}, {0x11370u, 0x11374u}, {0x11380u, 0x11389u},
    {0x1138Bu, 0x1138Bu}, {0x1138Eu, 0x1138Eu}, {0x11390u, 0x113B5u}, {0x113B7u, 0x113C0u},
    {0x113C2u, 0x113C2u}, {0x113C5u, 0x113C5u}, {0x113C7u, 0x113CAu}, {0x113CCu, 0x113D3u},
    {0x113E1u, 0x113E2u}, {0x11400u, 0x1144Au}, {0x1145Eu, 0x11461u}, {0x11480u, 0x114C5u},
    {0x114C7u, 0x114C7u}, {0x11580u, 0x115B5u}, {0x115B8u, 0x115C0u}, {0x115D8u, 0x115DDu},
    {0x11600u, 0x11640u}, {0x11644u, 0x11644u}, {0x11680u, 0x116B8u}, {0x11700u, 0x1171Au},
    {0x1171Du, 0x1172Bu}, {0x11740u, 0x11746u}, {0x11800u, 0x1183Au}, {0x118A0u, 0x118DFu},
    {0x118FFu, 0x11906u}, {0x11909u, 0x11909u}, {0x1190Cu, 0x11913u}, {0x11915u, 0x11916u},
    {0x11918u, 0x11935u}, {0x11937u, 0x11938u}, {0x1193Bu, 0x11943u}, {0x119A0u, 0x119A7u},
    {0x119AAu, 0x119D7u}, {0x119DAu, 0x119E1u}, {0x119E3u, 0x119E4u}, {0x11A00u, 0x11A3Eu},
    {0x11A47u, 0x11A47u}, {0x11A50u, 0x11A99u}, {0x11A9Du, 0x11A9Du}, {0x11AB0u, 0x11AF8u},
    {0x11BC0u, 0x11BE0u}, {0x11C00u, 0x11C08u}, {0x11C0Au, 0x11C36u}, {0x11C38u, 0x11C40u},
    {0x11C72u, 0x11C8Fu}, {0x11C92u, 0x11CA7u}, {0x11CA9u, 0x11CB6u}, {0x11D00u, 0x11D06u},
    {0x11D08u, 0x11D09u}, {0x11D0Bu, 0x11D36u}, {0x11D3Au, 0x11D3Au}, {0x11D3Cu, 0x11D3Du},
    {0x11D3Fu, 0x11D47u}, {0x11D60u, 0x11D65u}, {0x11D67u, 0x11D68u}, {0x11D6Au, 0x11D8Eu},
    {0x11D90u, 0x11D91u}, {0x11D93u, 0x11D98u}, {0x11EE0u, 0x11EF6u}, {0x11F00u, 0x11F10u},
    {0x11F12u, 0x11F3Au}, {0x11F3Eu, 0x11F42u}, {0x11F5Au, 0x11F5Au}, {0x11FB0u, 0x11FB0u},
    {0x12000u, 0x12399u}, {0x12480u, 0x12543u}, {0x12F90u, 0x12FF0u}, {0x13000u, 0x1342Fu},
    {0x13440u, 0x13455u}, {0x13460u, 0x143FAu}, {0x14400u, 0x14646u}, {0x16100u, 0x1612Fu},
    {0x16800u, 0x16A38u}, {0x16A40u, 0x16A5Eu}, {0x16A70u, 0x16ABEu}, {0x16AD0u, 0x16AEDu},
    {0x16AF0u, 0x16AF4u}, {0x16B00u, 0x16B36u}, {0x16B40u, 0x16B43u}, {0x16B63u, 0x16B77u},
    {0x16B7Du, 0x16B8Fu}, {0x16D40u, 0x16D6Cu}, {0x16E40u, 0x16E7Fu}, {0x16F00u, 0x16F4Au},
    {0x16F4Fu, 0x16F87u}, {0x16F8Fu, 0x16F9Fu}, {0x16FE0u, 0x16FE1u}, {0x16FE3u, 0x16FE4u},
    {0x16FF0u, 0x16FF1u}, {0x17000u, 0x187F7u}, {0x18800u, 0x18CD5u}, {0x18CFFu, 0x18D08u},
    {0x1AFF0u, 0x1AFF3u}, {0x1AFF5u, 0x1AFFBu}, {0x1AFFDu, 0x1AFFEu}, {0x1B000u, 0x1B122u},
    {0x1B132u, 0x1B132u}, {0x1B150u, 0x1B152u}, {0x1B155u, 0x1B155u}, {0x1B164u, 0x1B167u},
    {0x1B170u, 0x1B2FBu}, {0x1BC00u, 0x1BC6Au}, {0x1BC70u, 0x1BC7Cu}, {0x1BC80u, 0x1BC88u},
    {0x1BC90u, 0x1BC99u}, {0x1BC9Du, 0x1BC9Eu}, {0x1CF00u, 0x1CF2Du}, {0x1CF30u, 0x1CF46u},
    {0x1D165u, 0x1D169u}, {0x1D16Du, 0x1D172u}, {0x1D17Bu, 0x1D182u}, {0x1D185u, 0x1D18Bu},
    {0x1D1AAu, 0x1D1ADu}, {0x1D242u, 0x1D244u}, {0x1D400u, 0x1D454u}, {0x1D456u, 0x1D49Cu},
    {0x1D49Eu, 0x1D49Fu}, {0x1D4A2u, 0x1D4A2u}, {0x1D4A5u, 0x1D4A6u}, {0x1D4A9u, 0x1D4ACu},
    {0x1D4AEu, 0x1D4B9u}, {0x1D4BBu, 0x1D4BBu}, {0x1D4BDu, 0x1D4C3u}, {0x1D4C5u, 0x1D505u},
    {0x1D507u, 0x1D50Au}, {0x1D50Du, 0x1D514u}, {0x1D516u, 0x1D51Cu}, {0x1D51Eu, 0x1D539u},
    {0x1D53Bu, 0x1D53Eu}, {0x1D540u, 0x1D544u}, {0x1D546u, 0x1D546u}, {0x1D54Au, 0x1D550u},
    {0x1D552u, 0x1D6A5u}, {0x1D6A8u, 0x1D6C0u}, {0x1D6C2u, 0x1D6DAu}, {0x1D6DCu, 0x1D6FAu},
    {0x1D6FCu, 0x1D714u}, {0x1D716u, 0x1D734u}, {0x1D736u, 0x1D74Eu}, {0x1D750u, 0x1D76Eu},
    {0x1D770u, 0x1D788u}, {0x1D78Au, 0x1D7A8u}, {0x1D7AAu, 0x1D7C2u}, {0x1D7C4u, 0x1D7CBu},
    {0x1DA00u, 0x1DA36u}, {0x1DA3Bu, 0x1DA6Cu}, {0x1DA75u, 0x1DA75u}, {0x1DA84u, 0x1DA84u},
    {0x1DA9Bu, 0x1DA9Fu}, {0x1DAA1u, 0x1DAAFu}, {0x1DF00u, 0x1DF1Eu}, {0x1DF25u, 0x1DF2Au},
    {0x1E000u, 0x1E006u}, {0x1E008u, 0x1E018u}, {0x1E01Bu, 0x1E021u}, {0x1E023u, 0x1E024u},
    {0x1E026u, 0x1E02Au}, {0x1E030u, 0x1E06Du}, {0x1E08Fu, 0x1E08Fu}, {0x1E100u, 0x1E12Cu},
    {0x1E130u, 0x1E13Du}, {0x1E14Eu, 0x1E14Eu}, {0x1E290u, 0x1E2AEu}, {0x1E2C0u, 0x1E2EFu},
    {0x1E4D0u, 0x1E4EFu}, {0x1E5D0u, 0x1E5F0u}, {0x1E7E0u, 0x1E7E6u}, {0x1E7E8u, 0x1E7EBu},
    {0x1E7EDu, 0x1E7EEu}, {0x1E7F0u, 0x1E7FEu}, {0x1E800u, 0x1E8C4u}, {0x1E8D0u, 0x1E8D6u},
    {0x1E900u, 0x1E94Bu}, {0x1EE00u, 0x1EE03u}, {0x1EE05u, 0x1EE1Fu}, {0x1EE21u, 0x1EE22u},
    {0x1EE24u, 0x1EE24u}, {0x1EE27u, 0x1EE27u}, {0x1EE29u, 0x1EE32u}, {0x1EE34u, 0x1EE37u},
    {0x1EE39u, 0x1EE39u}, {0x1EE3Bu, 0x1EE3Bu}, {0x1EE42u, 0x1EE42u}, {0x1EE47u, 0x1EE47u},
    {0x1EE49u, 0x1EE49u}, {0x1EE4Bu, 0x1EE4Bu}, {0x1EE4Du, 0x1EE4Fu}, {0x1EE51u, 0x1EE52u},
    {0x1EE54u, 0x1EE54u}, {0x1EE57u, 0x1EE57u}, {0x1EE59u, 0x1EE59u}, {0x1EE5Bu, 0x1EE5Bu},
    {0x1EE5Du, 0x1EE5Du}, {0x1EE5Fu, 0x1EE5Fu}, {0x1EE61u, 0x1EE62u}, {0x1EE64u, 0x1EE64u},
    {0x1EE67u, 0x1EE6Au}, {0x1EE6Cu, 0x1EE72u}, {0x1EE74u, 0x1EE77u}, {0x1EE79u, 0x1EE7Cu},
    {0x1EE7Eu, 0x1EE7Eu}, {0x1EE80u, 0x1EE89u}, {0x1EE8Bu, 0x1EE9Bu}, {0x1EEA1u, 0x1EEA3u},
    {0x1EEA5u, 0x1EEA9u}, {0x1EEABu, 0x1EEBBu}, {0x20000u, 0x2A6DFu}, {0x2A700u, 0x2B739u},
    {0x2B740u, 0x2B81Du}, {0x2B820u, 0x2CEA1u}, {0x2CEB0u, 0x2EBE0u}, {0x2EBF0u, 0x2EE5Du},
    {0x2F800u, 0x2FA1Du}, {0x30000u, 0x3134Au}, {0x31350u, 0x323AFu}, {0xE0100u, 0xE01EFu},
};

// Unicode 16.0.0 \p{N} for cp >= 0x80 (143 ranges)
static constexpr CodepointRange kUnicodeNRanges[] = {
    {0x00B2u, 0x00B3u}, {0x00B9u, 0x00B9u}, {0x00BCu, 0x00BEu}, {0x0660u, 0x0669u},
    {0x06F0u, 0x06F9u}, {0x07C0u, 0x07C9u}, {0x0966u, 0x096Fu}, {0x09E6u, 0x09EFu},
    {0x09F4u, 0x09F9u}, {0x0A66u, 0x0A6Fu}, {0x0AE6u, 0x0AEFu}, {0x0B66u, 0x0B6Fu},
    {0x0B72u, 0x0B77u}, {0x0BE6u, 0x0BF2u}, {0x0C66u, 0x0C6Fu}, {0x0C78u, 0x0C7Eu},
    {0x0CE6u, 0x0CEFu}, {0x0D58u, 0x0D5Eu}, {0x0D66u, 0x0D78u}, {0x0DE6u, 0x0DEFu},
    {0x0E50u, 0x0E59u}, {0x0ED0u, 0x0ED9u}, {0x0F20u, 0x0F33u}, {0x1040u, 0x1049u},
    {0x1090u, 0x1099u}, {0x1369u, 0x137Cu}, {0x16EEu, 0x16F0u}, {0x17E0u, 0x17E9u},
    {0x17F0u, 0x17F9u}, {0x1810u, 0x1819u}, {0x1946u, 0x194Fu}, {0x19D0u, 0x19DAu},
    {0x1A80u, 0x1A89u}, {0x1A90u, 0x1A99u}, {0x1B50u, 0x1B59u}, {0x1BB0u, 0x1BB9u},
    {0x1C40u, 0x1C49u}, {0x1C50u, 0x1C59u}, {0x2070u, 0x2070u}, {0x2074u, 0x2079u},
    {0x2080u, 0x2089u}, {0x2150u, 0x2182u}, {0x2185u, 0x2189u}, {0x2460u, 0x249Bu},
    {0x24EAu, 0x24FFu}, {0x2776u, 0x2793u}, {0x2CFDu, 0x2CFDu}, {0x3007u, 0x3007u},
    {0x3021u, 0x3029u}, {0x3038u, 0x303Au}, {0x3192u, 0x3195u}, {0x3220u, 0x3229u},
    {0x3248u, 0x324Fu}, {0x3251u, 0x325Fu}, {0x3280u, 0x3289u}, {0x32B1u, 0x32BFu},
    {0xA620u, 0xA629u}, {0xA6E6u, 0xA6EFu}, {0xA830u, 0xA835u}, {0xA8D0u, 0xA8D9u},
    {0xA900u, 0xA909u}, {0xA9D0u, 0xA9D9u}, {0xA9F0u, 0xA9F9u}, {0xAA50u, 0xAA59u},
    {0xABF0u, 0xABF9u}, {0xFF10u, 0xFF19u}, {0x10107u, 0x10133u}, {0x10140u, 0x10178u},
    {0x1018Au, 0x1018Bu}, {0x102E1u, 0x102FBu}, {0x10320u, 0x10323u}, {0x10341u, 0x10341u},
    {0x1034Au, 0x1034Au}, {0x103D1u, 0x103D5u}, {0x104A0u, 0x104A9u}, {0x10858u, 0x1085Fu},
    {0x10879u, 0x1087Fu}, {0x108A7u, 0x108AFu}, {0x108FBu, 0x108FFu}, {0x10916u, 0x1091Bu},
    {0x109BCu, 0x109BDu}, {0x109C0u, 0x109CFu}, {0x109D2u, 0x109FFu}, {0x10A40u, 0x10A48u},
    {0x10A7Du, 0x10A7Eu}, {0x10A9Du, 0x10A9Fu}, {0x10AEBu, 0x10AEFu}, {0x10B58u, 0x10B5Fu},
    {0x10B78u, 0x10B7Fu}, {0x10BA9u, 0x10BAFu}, {0x10CFAu, 0x10CFFu}, {0x10D30u, 0x10D39u},
    {0x10D40u, 0x10D49u}, {0x10E60u, 0x10E7Eu}, {0x10F1Du, 0x10F26u}, {0x10F51u, 0x10F54u},
    {0x10FC5u, 0x10FCBu}, {0x11052u, 0x1106Fu}, {0x110F0u, 0x110F9u}, {0x11136u, 0x1113Fu},
    {0x111D0u, 0x111D9u}, {0x111E1u, 0x111F4u}, {0x112F0u, 0x112F9u}, {0x11450u, 0x11459u},
    {0x114D0u, 0x114D9u}, {0x11650u, 0x11659u}, {0x116C0u, 0x116C9u}, {0x116D0u, 0x116E3u},
    {0x11730u, 0x1173Bu}, {0x118E0u, 0x118F2u}, {0x11950u, 0x11959u}, {0x11BF0u, 0x11BF9u},
    {0x11C50u, 0x11C6Cu}, {0x11D50u, 0x11D59u}, {0x11DA0u, 0x11DA9u}, {0x11F50u, 0x11F59u},
    {0x11FC0u, 0x11FD4u}, {0x12400u, 0x1246Eu}, {0x16130u, 0x16139u}, {0x16A60u, 0x16A69u},
    {0x16AC0u, 0x16AC9u}, {0x16B50u, 0x16B59u}, {0x16B5Bu, 0x16B61u}, {0x16D70u, 0x16D79u},
    {0x16E80u, 0x16E96u}, {0x1CCF0u, 0x1CCF9u}, {0x1D2C0u, 0x1D2D3u}, {0x1D2E0u, 0x1D2F3u},
    {0x1D360u, 0x1D378u}, {0x1D7CEu, 0x1D7FFu}, {0x1E140u, 0x1E149u}, {0x1E2F0u, 0x1E2F9u},
    {0x1E4F0u, 0x1E4F9u}, {0x1E5F1u, 0x1E5FAu}, {0x1E8C7u, 0x1E8CFu}, {0x1E950u, 0x1E959u},
    {0x1EC71u, 0x1ECABu}, {0x1ECADu, 0x1ECAFu}, {0x1ECB1u, 0x1ECB4u}, {0x1ED01u, 0x1ED2Du},
    {0x1ED2Fu, 0x1ED3Du}, {0x1F100u, 0x1F10Cu}, {0x1FBF0u, 0x1FBF9u},
};

// Unicode 16.0.0 (\p{Lu} | \p{Lt}) for cp >= 0x80 (653 ranges)
static constexpr CodepointRange kUnicodeLuLtRanges[] = {
    {0x00C0u, 0x00D6u}, {0x00D8u, 0x00DEu}, {0x0100u, 0x0100u}, {0x0102u, 0x0102u},
    {0x0104u, 0x0104u}, {0x0106u, 0x0106u}, {0x0108u, 0x0108u}, {0x010Au, 0x010Au},
    {0x010Cu, 0x010Cu}, {0x010Eu, 0x010Eu}, {0x0110u, 0x0110u}, {0x0112u, 0x0112u},
    {0x0114u, 0x0114u}, {0x0116u, 0x0116u}, {0x0118u, 0x0118u}, {0x011Au, 0x011Au},
    {0x011Cu, 0x011Cu}, {0x011Eu, 0x011Eu}, {0x0120u, 0x0120u}, {0x0122u, 0x0122u},
    {0x0124u, 0x0124u}, {0x0126u, 0x0126u}, {0x0128u, 0x0128u}, {0x012Au, 0x012Au},
    {0x012Cu, 0x012Cu}, {0x012Eu, 0x012Eu}, {0x0130u, 0x0130u}, {0x0132u, 0x0132u},
    {0x0134u, 0x0134u}, {0x0136u, 0x0136u}, {0x0139u, 0x0139u}, {0x013Bu, 0x013Bu},
    {0x013Du, 0x013Du}, {0x013Fu, 0x013Fu}, {0x0141u, 0x0141u}, {0x0143u, 0x0143u},
    {0x0145u, 0x0145u}, {0x0147u, 0x0147u}, {0x014Au, 0x014Au}, {0x014Cu, 0x014Cu},
    {0x014Eu, 0x014Eu}, {0x0150u, 0x0150u}, {0x0152u, 0x0152u}, {0x0154u, 0x0154u},
    {0x0156u, 0x0156u}, {0x0158u, 0x0158u}, {0x015Au, 0x015Au}, {0x015Cu, 0x015Cu},
    {0x015Eu, 0x015Eu}, {0x0160u, 0x0160u}, {0x0162u, 0x0162u}, {0x0164u, 0x0164u},
    {0x0166u, 0x0166u}, {0x0168u, 0x0168u}, {0x016Au, 0x016Au}, {0x016Cu, 0x016Cu},
    {0x016Eu, 0x016Eu}, {0x0170u, 0x0170u}, {0x0172u, 0x0172u}, {0x0174u, 0x0174u},
    {0x0176u, 0x0176u}, {0x0178u, 0x0179u}, {0x017Bu, 0x017Bu}, {0x017Du, 0x017Du},
    {0x0181u, 0x0182u}, {0x0184u, 0x0184u}, {0x0186u, 0x0187u}, {0x0189u, 0x018Bu},
    {0x018Eu, 0x0191u}, {0x0193u, 0x0194u}, {0x0196u, 0x0198u}, {0x019Cu, 0x019Du},
    {0x019Fu, 0x01A0u}, {0x01A2u, 0x01A2u}, {0x01A4u, 0x01A4u}, {0x01A6u, 0x01A7u},
    {0x01A9u, 0x01A9u}, {0x01ACu, 0x01ACu}, {0x01AEu, 0x01AFu}, {0x01B1u, 0x01B3u},
    {0x01B5u, 0x01B5u}, {0x01B7u, 0x01B8u}, {0x01BCu, 0x01BCu}, {0x01C4u, 0x01C5u},
    {0x01C7u, 0x01C8u}, {0x01CAu, 0x01CBu}, {0x01CDu, 0x01CDu}, {0x01CFu, 0x01CFu},
    {0x01D1u, 0x01D1u}, {0x01D3u, 0x01D3u}, {0x01D5u, 0x01D5u}, {0x01D7u, 0x01D7u},
    {0x01D9u, 0x01D9u}, {0x01DBu, 0x01DBu}, {0x01DEu, 0x01DEu}, {0x01E0u, 0x01E0u},
    {0x01E2u, 0x01E2u}, {0x01E4u, 0x01E4u}, {0x01E6u, 0x01E6u}, {0x01E8u, 0x01E8u},
    {0x01EAu, 0x01EAu}, {0x01ECu, 0x01ECu}, {0x01EEu, 0x01EEu}, {0x01F1u, 0x01F2u},
    {0x01F4u, 0x01F4u}, {0x01F6u, 0x01F8u}, {0x01FAu, 0x01FAu}, {0x01FCu, 0x01FCu},
    {0x01FEu, 0x01FEu}, {0x0200u, 0x0200u}, {0x0202u, 0x0202u}, {0x0204u, 0x0204u},
    {0x0206u, 0x0206u}, {0x0208u, 0x0208u}, {0x020Au, 0x020Au}, {0x020Cu, 0x020Cu},
    {0x020Eu, 0x020Eu}, {0x0210u, 0x0210u}, {0x0212u, 0x0212u}, {0x0214u, 0x0214u},
    {0x0216u, 0x0216u}, {0x0218u, 0x0218u}, {0x021Au, 0x021Au}, {0x021Cu, 0x021Cu},
    {0x021Eu, 0x021Eu}, {0x0220u, 0x0220u}, {0x0222u, 0x0222u}, {0x0224u, 0x0224u},
    {0x0226u, 0x0226u}, {0x0228u, 0x0228u}, {0x022Au, 0x022Au}, {0x022Cu, 0x022Cu},
    {0x022Eu, 0x022Eu}, {0x0230u, 0x0230u}, {0x0232u, 0x0232u}, {0x023Au, 0x023Bu},
    {0x023Du, 0x023Eu}, {0x0241u, 0x0241u}, {0x0243u, 0x0246u}, {0x0248u, 0x0248u},
    {0x024Au, 0x024Au}, {0x024Cu, 0x024Cu}, {0x024Eu, 0x024Eu}, {0x0370u, 0x0370u},
    {0x0372u, 0x0372u}, {0x0376u, 0x0376u}, {0x037Fu, 0x037Fu}, {0x0386u, 0x0386u},
    {0x0388u, 0x038Au}, {0x038Cu, 0x038Cu}, {0x038Eu, 0x038Fu}, {0x0391u, 0x03A1u},
    {0x03A3u, 0x03ABu}, {0x03CFu, 0x03CFu}, {0x03D2u, 0x03D4u}, {0x03D8u, 0x03D8u},
    {0x03DAu, 0x03DAu}, {0x03DCu, 0x03DCu}, {0x03DEu, 0x03DEu}, {0x03E0u, 0x03E0u},
    {0x03E2u, 0x03E2u}, {0x03E4u, 0x03E4u}, {0x03E6u, 0x03E6u}, {0x03E8u, 0x03E8u},
    {0x03EAu, 0x03EAu}, {0x03ECu, 0x03ECu}, {0x03EEu, 0x03EEu}, {0x03F4u, 0x03F4u},
    {0x03F7u, 0x03F7u}, {0x03F9u, 0x03FAu}, {0x03FDu, 0x042Fu}, {0x0460u, 0x0460u},
    {0x0462u, 0x0462u}, {0x0464u, 0x0464u}, {0x0466u, 0x0466u}, {0x0468u, 0x0468u},
    {0x046Au, 0x046Au}, {0x046Cu, 0x046Cu}, {0x046Eu, 0x046Eu}, {0x0470u, 0x0470u},
    {0x0472u, 0x0472u}, {0x0474u, 0x0474u}, {0x0476u, 0x0476u}, {0x0478u, 0x0478u},
    {0x047Au, 0x047Au}, {0x047Cu, 0x047Cu}, {0x047Eu, 0x047Eu}, {0x0480u, 0x0480u},
    {0x048Au, 0x048Au}, {0x048Cu, 0x048Cu}, {0x048Eu, 0x048Eu}, {0x0490u, 0x0490u},
    {0x0492u, 0x0492u}, {0x0494u, 0x0494u}, {0x0496u, 0x0496u}, {0x0498u, 0x0498u},
    {0x049Au, 0x049Au}, {0x049Cu, 0x049Cu}, {0x049Eu, 0x049Eu}, {0x04A0u, 0x04A0u},
    {0x04A2u, 0x04A2u}, {0x04A4u, 0x04A4u}, {0x04A6u, 0x04A6u}, {0x04A8u, 0x04A8u},
    {0x04AAu, 0x04AAu}, {0x04ACu, 0x04ACu}, {0x04AEu, 0x04AEu}, {0x04B0u, 0x04B0u},
    {0x04B2u, 0x04B2u}, {0x04B4u, 0x04B4u}, {0x04B6u, 0x04B6u}, {0x04B8u, 0x04B8u},
    {0x04BAu, 0x04BAu}, {0x04BCu, 0x04BCu}, {0x04BEu, 0x04BEu}, {0x04C0u, 0x04C1u},
    {0x04C3u, 0x04C3u}, {0x04C5u, 0x04C5u}, {0x04C7u, 0x04C7u}, {0x04C9u, 0x04C9u},
    {0x04CBu, 0x04CBu}, {0x04CDu, 0x04CDu}, {0x04D0u, 0x04D0u}, {0x04D2u, 0x04D2u},
    {0x04D4u, 0x04D4u}, {0x04D6u, 0x04D6u}, {0x04D8u, 0x04D8u}, {0x04DAu, 0x04DAu},
    {0x04DCu, 0x04DCu}, {0x04DEu, 0x04DEu}, {0x04E0u, 0x04E0u}, {0x04E2u, 0x04E2u},
    {0x04E4u, 0x04E4u}, {0x04E6u, 0x04E6u}, {0x04E8u, 0x04E8u}, {0x04EAu, 0x04EAu},
    {0x04ECu, 0x04ECu}, {0x04EEu, 0x04EEu}, {0x04F0u, 0x04F0u}, {0x04F2u, 0x04F2u},
    {0x04F4u, 0x04F4u}, {0x04F6u, 0x04F6u}, {0x04F8u, 0x04F8u}, {0x04FAu, 0x04FAu},
    {0x04FCu, 0x04FCu}, {0x04FEu, 0x04FEu}, {0x0500u, 0x0500u}, {0x0502u, 0x0502u},
    {0x0504u, 0x0504u}, {0x0506u, 0x0506u}, {0x0508u, 0x0508u}, {0x050Au, 0x050Au},
    {0x050Cu, 0x050Cu}, {0x050Eu, 0x050Eu}, {0x0510u, 0x0510u}, {0x0512u, 0x0512u},
    {0x0514u, 0x0514u}, {0x0516u, 0x0516u}, {0x0518u, 0x0518u}, {0x051Au, 0x051Au},
    {0x051Cu, 0x051Cu}, {0x051Eu, 0x051Eu}, {0x0520u, 0x0520u}, {0x0522u, 0x0522u},
    {0x0524u, 0x0524u}, {0x0526u, 0x0526u}, {0x0528u, 0x0528u}, {0x052Au, 0x052Au},
    {0x052Cu, 0x052Cu}, {0x052Eu, 0x052Eu}, {0x0531u, 0x0556u}, {0x10A0u, 0x10C5u},
    {0x10C7u, 0x10C7u}, {0x10CDu, 0x10CDu}, {0x13A0u, 0x13F5u}, {0x1C89u, 0x1C89u},
    {0x1C90u, 0x1CBAu}, {0x1CBDu, 0x1CBFu}, {0x1E00u, 0x1E00u}, {0x1E02u, 0x1E02u},
    {0x1E04u, 0x1E04u}, {0x1E06u, 0x1E06u}, {0x1E08u, 0x1E08u}, {0x1E0Au, 0x1E0Au},
    {0x1E0Cu, 0x1E0Cu}, {0x1E0Eu, 0x1E0Eu}, {0x1E10u, 0x1E10u}, {0x1E12u, 0x1E12u},
    {0x1E14u, 0x1E14u}, {0x1E16u, 0x1E16u}, {0x1E18u, 0x1E18u}, {0x1E1Au, 0x1E1Au},
    {0x1E1Cu, 0x1E1Cu}, {0x1E1Eu, 0x1E1Eu}, {0x1E20u, 0x1E20u}, {0x1E22u, 0x1E22u},
    {0x1E24u, 0x1E24u}, {0x1E26u, 0x1E26u}, {0x1E28u, 0x1E28u}, {0x1E2Au, 0x1E2Au},
    {0x1E2Cu, 0x1E2Cu}, {0x1E2Eu, 0x1E2Eu}, {0x1E30u, 0x1E30u}, {0x1E32u, 0x1E32u},
    {0x1E34u, 0x1E34u}, {0x1E36u, 0x1E36u}, {0x1E38u, 0x1E38u}, {0x1E3Au, 0x1E3Au},
    {0x1E3Cu, 0x1E3Cu}, {0x1E3Eu, 0x1E3Eu}, {0x1E40u, 0x1E40u}, {0x1E42u, 0x1E42u},
    {0x1E44u, 0x1E44u}, {0x1E46u, 0x1E46u}, {0x1E48u, 0x1E48u}, {0x1E4Au, 0x1E4Au},
    {0x1E4Cu, 0x1E4Cu}, {0x1E4Eu, 0x1E4Eu}, {0x1E50u, 0x1E50u}, {0x1E52u, 0x1E52u},
    {0x1E54u, 0x1E54u}, {0x1E56u, 0x1E56u}, {0x1E58u, 0x1E58u}, {0x1E5Au, 0x1E5Au},
    {0x1E5Cu, 0x1E5Cu}, {0x1E5Eu, 0x1E5Eu}, {0x1E60u, 0x1E60u}, {0x1E62u, 0x1E62u},
    {0x1E64u, 0x1E64u}, {0x1E66u, 0x1E66u}, {0x1E68u, 0x1E68u}, {0x1E6Au, 0x1E6Au},
    {0x1E6Cu, 0x1E6Cu}, {0x1E6Eu, 0x1E6Eu}, {0x1E70u, 0x1E70u}, {0x1E72u, 0x1E72u},
    {0x1E74u, 0x1E74u}, {0x1E76u, 0x1E76u}, {0x1E78u, 0x1E78u}, {0x1E7Au, 0x1E7Au},
    {0x1E7Cu, 0x1E7Cu}, {0x1E7Eu, 0x1E7Eu}, {0x1E80u, 0x1E80u}, {0x1E82u, 0x1E82u},
    {0x1E84u, 0x1E84u}, {0x1E86u, 0x1E86u}, {0x1E88u, 0x1E88u}, {0x1E8Au, 0x1E8Au},
    {0x1E8Cu, 0x1E8Cu}, {0x1E8Eu, 0x1E8Eu}, {0x1E90u, 0x1E90u}, {0x1E92u, 0x1E92u},
    {0x1E94u, 0x1E94u}, {0x1E9Eu, 0x1E9Eu}, {0x1EA0u, 0x1EA0u}, {0x1EA2u, 0x1EA2u},
    {0x1EA4u, 0x1EA4u}, {0x1EA6u, 0x1EA6u}, {0x1EA8u, 0x1EA8u}, {0x1EAAu, 0x1EAAu},
    {0x1EACu, 0x1EACu}, {0x1EAEu, 0x1EAEu}, {0x1EB0u, 0x1EB0u}, {0x1EB2u, 0x1EB2u},
    {0x1EB4u, 0x1EB4u}, {0x1EB6u, 0x1EB6u}, {0x1EB8u, 0x1EB8u}, {0x1EBAu, 0x1EBAu},
    {0x1EBCu, 0x1EBCu}, {0x1EBEu, 0x1EBEu}, {0x1EC0u, 0x1EC0u}, {0x1EC2u, 0x1EC2u},
    {0x1EC4u, 0x1EC4u}, {0x1EC6u, 0x1EC6u}, {0x1EC8u, 0x1EC8u}, {0x1ECAu, 0x1ECAu},
    {0x1ECCu, 0x1ECCu}, {0x1ECEu, 0x1ECEu}, {0x1ED0u, 0x1ED0u}, {0x1ED2u, 0x1ED2u},
    {0x1ED4u, 0x1ED4u}, {0x1ED6u, 0x1ED6u}, {0x1ED8u, 0x1ED8u}, {0x1EDAu, 0x1EDAu},
    {0x1EDCu, 0x1EDCu}, {0x1EDEu, 0x1EDEu}, {0x1EE0u, 0x1EE0u}, {0x1EE2u, 0x1EE2u},
    {0x1EE4u, 0x1EE4u}, {0x1EE6u, 0x1EE6u}, {0x1EE8u, 0x1EE8u}, {0x1EEAu, 0x1EEAu},
    {0x1EECu, 0x1EECu}, {0x1EEEu, 0x1EEEu}, {0x1EF0u, 0x1EF0u}, {0x1EF2u, 0x1EF2u},
    {0x1EF4u, 0x1EF4u}, {0x1EF6u, 0x1EF6u}, {0x1EF8u, 0x1EF8u}, {0x1EFAu, 0x1EFAu},
    {0x1EFCu, 0x1EFCu}, {0x1EFEu, 0x1EFEu}, {0x1F08u, 0x1F0Fu}, {0x1F18u, 0x1F1Du},
    {0x1F28u, 0x1F2Fu}, {0x1F38u, 0x1F3Fu}, {0x1F48u, 0x1F4Du}, {0x1F59u, 0x1F59u},
    {0x1F5Bu, 0x1F5Bu}, {0x1F5Du, 0x1F5Du}, {0x1F5Fu, 0x1F5Fu}, {0x1F68u, 0x1F6Fu},
    {0x1F88u, 0x1F8Fu}, {0x1F98u, 0x1F9Fu}, {0x1FA8u, 0x1FAFu}, {0x1FB8u, 0x1FBCu},
    {0x1FC8u, 0x1FCCu}, {0x1FD8u, 0x1FDBu}, {0x1FE8u, 0x1FECu}, {0x1FF8u, 0x1FFCu},
    {0x2102u, 0x2102u}, {0x2107u, 0x2107u}, {0x210Bu, 0x210Du}, {0x2110u, 0x2112u},
    {0x2115u, 0x2115u}, {0x2119u, 0x211Du}, {0x2124u, 0x2124u}, {0x2126u, 0x2126u},
    {0x2128u, 0x2128u}, {0x212Au, 0x212Du}, {0x2130u, 0x2133u}, {0x213Eu, 0x213Fu},
    {0x2145u, 0x2145u}, {0x2183u, 0x2183u}, {0x2C00u, 0x2C2Fu}, {0x2C60u, 0x2C60u},
    {0x2C62u, 0x2C64u}, {0x2C67u, 0x2C67u}, {0x2C69u, 0x2C69u}, {0x2C6Bu, 0x2C6Bu},
    {0x2C6Du, 0x2C70u}, {0x2C72u, 0x2C72u}, {0x2C75u, 0x2C75u}, {0x2C7Eu, 0x2C80u},
    {0x2C82u, 0x2C82u}, {0x2C84u, 0x2C84u}, {0x2C86u, 0x2C86u}, {0x2C88u, 0x2C88u},
    {0x2C8Au, 0x2C8Au}, {0x2C8Cu, 0x2C8Cu}, {0x2C8Eu, 0x2C8Eu}, {0x2C90u, 0x2C90u},
    {0x2C92u, 0x2C92u}, {0x2C94u, 0x2C94u}, {0x2C96u, 0x2C96u}, {0x2C98u, 0x2C98u},
    {0x2C9Au, 0x2C9Au}, {0x2C9Cu, 0x2C9Cu}, {0x2C9Eu, 0x2C9Eu}, {0x2CA0u, 0x2CA0u},
    {0x2CA2u, 0x2CA2u}, {0x2CA4u, 0x2CA4u}, {0x2CA6u, 0x2CA6u}, {0x2CA8u, 0x2CA8u},
    {0x2CAAu, 0x2CAAu}, {0x2CACu, 0x2CACu}, {0x2CAEu, 0x2CAEu}, {0x2CB0u, 0x2CB0u},
    {0x2CB2u, 0x2CB2u}, {0x2CB4u, 0x2CB4u}, {0x2CB6u, 0x2CB6u}, {0x2CB8u, 0x2CB8u},
    {0x2CBAu, 0x2CBAu}, {0x2CBCu, 0x2CBCu}, {0x2CBEu, 0x2CBEu}, {0x2CC0u, 0x2CC0u},
    {0x2CC2u, 0x2CC2u}, {0x2CC4u, 0x2CC4u}, {0x2CC6u, 0x2CC6u}, {0x2CC8u, 0x2CC8u},
    {0x2CCAu, 0x2CCAu}, {0x2CCCu, 0x2CCCu}, {0x2CCEu, 0x2CCEu}, {0x2CD0u, 0x2CD0u},
    {0x2CD2u, 0x2CD2u}, {0x2CD4u, 0x2CD4u}, {0x2CD6u, 0x2CD6u}, {0x2CD8u, 0x2CD8u},
    {0x2CDAu, 0x2CDAu}, {0x2CDCu, 0x2CDCu}, {0x2CDEu, 0x2CDEu}, {0x2CE0u, 0x2CE0u},
    {0x2CE2u, 0x2CE2u}, {0x2CEBu, 0x2CEBu}, {0x2CEDu, 0x2CEDu}, {0x2CF2u, 0x2CF2u},
    {0xA640u, 0xA640u}, {0xA642u, 0xA642u}, {0xA644u, 0xA644u}, {0xA646u, 0xA646u},
    {0xA648u, 0xA648u}, {0xA64Au, 0xA64Au}, {0xA64Cu, 0xA64Cu}, {0xA64Eu, 0xA64Eu},
    {0xA650u, 0xA650u}, {0xA652u, 0xA652u}, {0xA654u, 0xA654u}, {0xA656u, 0xA656u},
    {0xA658u, 0xA658u}, {0xA65Au, 0xA65Au}, {0xA65Cu, 0xA65Cu}, {0xA65Eu, 0xA65Eu},
    {0xA660u, 0xA660u}, {0xA662u, 0xA662u}, {0xA664u, 0xA664u}, {0xA666u, 0xA666u},
    {0xA668u, 0xA668u}, {0xA66Au, 0xA66Au}, {0xA66Cu, 0xA66Cu}, {0xA680u, 0xA680u},
    {0xA682u, 0xA682u}, {0xA684u, 0xA684u}, {0xA686u, 0xA686u}, {0xA688u, 0xA688u},
    {0xA68Au, 0xA68Au}, {0xA68Cu, 0xA68Cu}, {0xA68Eu, 0xA68Eu}, {0xA690u, 0xA690u},
    {0xA692u, 0xA692u}, {0xA694u, 0xA694u}, {0xA696u, 0xA696u}, {0xA698u, 0xA698u},
    {0xA69Au, 0xA69Au}, {0xA722u, 0xA722u}, {0xA724u, 0xA724u}, {0xA726u, 0xA726u},
    {0xA728u, 0xA728u}, {0xA72Au, 0xA72Au}, {0xA72Cu, 0xA72Cu}, {0xA72Eu, 0xA72Eu},
    {0xA732u, 0xA732u}, {0xA734u, 0xA734u}, {0xA736u, 0xA736u}, {0xA738u, 0xA738u},
    {0xA73Au, 0xA73Au}, {0xA73Cu, 0xA73Cu}, {0xA73Eu, 0xA73Eu}, {0xA740u, 0xA740u},
    {0xA742u, 0xA742u}, {0xA744u, 0xA744u}, {0xA746u, 0xA746u}, {0xA748u, 0xA748u},
    {0xA74Au, 0xA74Au}, {0xA74Cu, 0xA74Cu}, {0xA74Eu, 0xA74Eu}, {0xA750u, 0xA750u},
    {0xA752u, 0xA752u}, {0xA754u, 0xA754u}, {0xA756u, 0xA756u}, {0xA758u, 0xA758u},
    {0xA75Au, 0xA75Au}, {0xA75Cu, 0xA75Cu}, {0xA75Eu, 0xA75Eu}, {0xA760u, 0xA760u},
    {0xA762u, 0xA762u}, {0xA764u, 0xA764u}, {0xA766u, 0xA766u}, {0xA768u, 0xA768u},
    {0xA76Au, 0xA76Au}, {0xA76Cu, 0xA76Cu}, {0xA76Eu, 0xA76Eu}, {0xA779u, 0xA779u},
    {0xA77Bu, 0xA77Bu}, {0xA77Du, 0xA77Eu}, {0xA780u, 0xA780u}, {0xA782u, 0xA782u},
    {0xA784u, 0xA784u}, {0xA786u, 0xA786u}, {0xA78Bu, 0xA78Bu}, {0xA78Du, 0xA78Du},
    {0xA790u, 0xA790u}, {0xA792u, 0xA792u}, {0xA796u, 0xA796u}, {0xA798u, 0xA798u},
    {0xA79Au, 0xA79Au}, {0xA79Cu, 0xA79Cu}, {0xA79Eu, 0xA79Eu}, {0xA7A0u, 0xA7A0u},
    {0xA7A2u, 0xA7A2u}, {0xA7A4u, 0xA7A4u}, {0xA7A6u, 0xA7A6u}, {0xA7A8u, 0xA7A8u},
    {0xA7AAu, 0xA7AEu}, {0xA7B0u, 0xA7B4u}, {0xA7B6u, 0xA7B6u}, {0xA7B8u, 0xA7B8u},
    {0xA7BAu, 0xA7BAu}, {0xA7BCu, 0xA7BCu}, {0xA7BEu, 0xA7BEu}, {0xA7C0u, 0xA7C0u},
    {0xA7C2u, 0xA7C2u}, {0xA7C4u, 0xA7C7u}, {0xA7C9u, 0xA7C9u}, {0xA7CBu, 0xA7CCu},
    {0xA7D0u, 0xA7D0u}, {0xA7D6u, 0xA7D6u}, {0xA7D8u, 0xA7D8u}, {0xA7DAu, 0xA7DAu},
    {0xA7DCu, 0xA7DCu}, {0xA7F5u, 0xA7F5u}, {0xFF21u, 0xFF3Au}, {0x10400u, 0x10427u},
    {0x104B0u, 0x104D3u}, {0x10570u, 0x1057Au}, {0x1057Cu, 0x1058Au}, {0x1058Cu, 0x10592u},
    {0x10594u, 0x10595u}, {0x10C80u, 0x10CB2u}, {0x10D50u, 0x10D65u}, {0x118A0u, 0x118BFu},
    {0x16E40u, 0x16E5Fu}, {0x1D400u, 0x1D419u}, {0x1D434u, 0x1D44Du}, {0x1D468u, 0x1D481u},
    {0x1D49Cu, 0x1D49Cu}, {0x1D49Eu, 0x1D49Fu}, {0x1D4A2u, 0x1D4A2u}, {0x1D4A5u, 0x1D4A6u},
    {0x1D4A9u, 0x1D4ACu}, {0x1D4AEu, 0x1D4B5u}, {0x1D4D0u, 0x1D4E9u}, {0x1D504u, 0x1D505u},
    {0x1D507u, 0x1D50Au}, {0x1D50Du, 0x1D514u}, {0x1D516u, 0x1D51Cu}, {0x1D538u, 0x1D539u},
    {0x1D53Bu, 0x1D53Eu}, {0x1D540u, 0x1D544u}, {0x1D546u, 0x1D546u}, {0x1D54Au, 0x1D550u},
    {0x1D56Cu, 0x1D585u}, {0x1D5A0u, 0x1D5B9u}, {0x1D5D4u, 0x1D5EDu}, {0x1D608u, 0x1D621u},
    {0x1D63Cu, 0x1D655u}, {0x1D670u, 0x1D689u}, {0x1D6A8u, 0x1D6C0u}, {0x1D6E2u, 0x1D6FAu},
    {0x1D71Cu, 0x1D734u}, {0x1D756u, 0x1D76Eu}, {0x1D790u, 0x1D7A8u}, {0x1D7CAu, 0x1D7CAu},
    {0x1E900u, 0x1E921u},
};

// Unicode 16.0.0 \p{Ll} for cp >= 0x80 (661 ranges)
static constexpr CodepointRange kUnicodeLlRanges[] = {
    {0x00B5u, 0x00B5u}, {0x00DFu, 0x00F6u}, {0x00F8u, 0x00FFu}, {0x0101u, 0x0101u},
    {0x0103u, 0x0103u}, {0x0105u, 0x0105u}, {0x0107u, 0x0107u}, {0x0109u, 0x0109u},
    {0x010Bu, 0x010Bu}, {0x010Du, 0x010Du}, {0x010Fu, 0x010Fu}, {0x0111u, 0x0111u},
    {0x0113u, 0x0113u}, {0x0115u, 0x0115u}, {0x0117u, 0x0117u}, {0x0119u, 0x0119u},
    {0x011Bu, 0x011Bu}, {0x011Du, 0x011Du}, {0x011Fu, 0x011Fu}, {0x0121u, 0x0121u},
    {0x0123u, 0x0123u}, {0x0125u, 0x0125u}, {0x0127u, 0x0127u}, {0x0129u, 0x0129u},
    {0x012Bu, 0x012Bu}, {0x012Du, 0x012Du}, {0x012Fu, 0x012Fu}, {0x0131u, 0x0131u},
    {0x0133u, 0x0133u}, {0x0135u, 0x0135u}, {0x0137u, 0x0138u}, {0x013Au, 0x013Au},
    {0x013Cu, 0x013Cu}, {0x013Eu, 0x013Eu}, {0x0140u, 0x0140u}, {0x0142u, 0x0142u},
    {0x0144u, 0x0144u}, {0x0146u, 0x0146u}, {0x0148u, 0x0149u}, {0x014Bu, 0x014Bu},
    {0x014Du, 0x014Du}, {0x014Fu, 0x014Fu}, {0x0151u, 0x0151u}, {0x0153u, 0x0153u},
    {0x0155u, 0x0155u}, {0x0157u, 0x0157u}, {0x0159u, 0x0159u}, {0x015Bu, 0x015Bu},
    {0x015Du, 0x015Du}, {0x015Fu, 0x015Fu}, {0x0161u, 0x0161u}, {0x0163u, 0x0163u},
    {0x0165u, 0x0165u}, {0x0167u, 0x0167u}, {0x0169u, 0x0169u}, {0x016Bu, 0x016Bu},
    {0x016Du, 0x016Du}, {0x016Fu, 0x016Fu}, {0x0171u, 0x0171u}, {0x0173u, 0x0173u},
    {0x0175u, 0x0175u}, {0x0177u, 0x0177u}, {0x017Au, 0x017Au}, {0x017Cu, 0x017Cu},
    {0x017Eu, 0x0180u}, {0x0183u, 0x0183u}, {0x0185u, 0x0185u}, {0x0188u, 0x0188u},
    {0x018Cu, 0x018Du}, {0x0192u, 0x0192u}, {0x0195u, 0x0195u}, {0x0199u, 0x019Bu},
    {0x019Eu, 0x019Eu}, {0x01A1u, 0x01A1u}, {0x01A3u, 0x01A3u}, {0x01A5u, 0x01A5u},
    {0x01A8u, 0x01A8u}, {0x01AAu, 0x01ABu}, {0x01ADu, 0x01ADu}, {0x01B0u, 0x01B0u},
    {0x01B4u, 0x01B4u}, {0x01B6u, 0x01B6u}, {0x01B9u, 0x01BAu}, {0x01BDu, 0x01BFu},
    {0x01C6u, 0x01C6u}, {0x01C9u, 0x01C9u}, {0x01CCu, 0x01CCu}, {0x01CEu, 0x01CEu},
    {0x01D0u, 0x01D0u}, {0x01D2u, 0x01D2u}, {0x01D4u, 0x01D4u}, {0x01D6u, 0x01D6u},
    {0x01D8u, 0x01D8u}, {0x01DAu, 0x01DAu}, {0x01DCu, 0x01DDu}, {0x01DFu, 0x01DFu},
    {0x01E1u, 0x01E1u}, {0x01E3u, 0x01E3u}, {0x01E5u, 0x01E5u}, {0x01E7u, 0x01E7u},
    {0x01E9u, 0x01E9u}, {0x01EBu, 0x01EBu}, {0x01EDu, 0x01EDu}, {0x01EFu, 0x01F0u},
    {0x01F3u, 0x01F3u}, {0x01F5u, 0x01F5u}, {0x01F9u, 0x01F9u}, {0x01FBu, 0x01FBu},
    {0x01FDu, 0x01FDu}, {0x01FFu, 0x01FFu}, {0x0201u, 0x0201u}, {0x0203u, 0x0203u},
    {0x0205u, 0x0205u}, {0x0207u, 0x0207u}, {0x0209u, 0x0209u}, {0x020Bu, 0x020Bu},
    {0x020Du, 0x020Du}, {0x020Fu, 0x020Fu}, {0x0211u, 0x0211u}, {0x0213u, 0x0213u},
    {0x0215u, 0x0215u}, {0x0217u, 0x0217u}, {0x0219u, 0x0219u}, {0x021Bu, 0x021Bu},
    {0x021Du, 0x021Du}, {0x021Fu, 0x021Fu}, {0x0221u, 0x0221u}, {0x0223u, 0x0223u},
    {0x0225u, 0x0225u}, {0x0227u, 0x0227u}, {0x0229u, 0x0229u}, {0x022Bu, 0x022Bu},
    {0x022Du, 0x022Du}, {0x022Fu, 0x022Fu}, {0x0231u, 0x0231u}, {0x0233u, 0x0239u},
    {0x023Cu, 0x023Cu}, {0x023Fu, 0x0240u}, {0x0242u, 0x0242u}, {0x0247u, 0x0247u},
    {0x0249u, 0x0249u}, {0x024Bu, 0x024Bu}, {0x024Du, 0x024Du}, {0x024Fu, 0x0293u},
    {0x0295u, 0x02AFu}, {0x0371u, 0x0371u}, {0x0373u, 0x0373u}, {0x0377u, 0x0377u},
    {0x037Bu, 0x037Du}, {0x0390u, 0x0390u}, {0x03ACu, 0x03CEu}, {0x03D0u, 0x03D1u},
    {0x03D5u, 0x03D7u}, {0x03D9u, 0x03D9u}, {0x03DBu, 0x03DBu}, {0x03DDu, 0x03DDu},
    {0x03DFu, 0x03DFu}, {0x03E1u, 0x03E1u}, {0x03E3u, 0x03E3u}, {0x03E5u, 0x03E5u},
    {0x03E7u, 0x03E7u}, {0x03E9u, 0x03E9u}, {0x03EBu, 0x03EBu}, {0x03EDu, 0x03EDu},
    {0x03EFu, 0x03F3u}, {0x03F5u, 0x03F5u}, {0x03F8u, 0x03F8u}, {0x03FBu, 0x03FCu},
    {0x0430u, 0x045Fu}, {0x0461u, 0x0461u}, {0x0463u, 0x0463u}, {0x0465u, 0x0465u},
    {0x0467u, 0x0467u}, {0x0469u, 0x0469u}, {0x046Bu, 0x046Bu}, {0x046Du, 0x046Du},
    {0x046Fu, 0x046Fu}, {0x0471u, 0x0471u}, {0x0473u, 0x0473u}, {0x0475u, 0x0475u},
    {0x0477u, 0x0477u}, {0x0479u, 0x0479u}, {0x047Bu, 0x047Bu}, {0x047Du, 0x047Du},
    {0x047Fu, 0x047Fu}, {0x0481u, 0x0481u}, {0x048Bu, 0x048Bu}, {0x048Du, 0x048Du},
    {0x048Fu, 0x048Fu}, {0x0491u, 0x0491u}, {0x0493u, 0x0493u}, {0x0495u, 0x0495u},
    {0x0497u, 0x0497u}, {0x0499u, 0x0499u}, {0x049Bu, 0x049Bu}, {0x049Du, 0x049Du},
    {0x049Fu, 0x049Fu}, {0x04A1u, 0x04A1u}, {0x04A3u, 0x04A3u}, {0x04A5u, 0x04A5u},
    {0x04A7u, 0x04A7u}, {0x04A9u, 0x04A9u}, {0x04ABu, 0x04ABu}, {0x04ADu, 0x04ADu},
    {0x04AFu, 0x04AFu}, {0x04B1u, 0x04B1u}, {0x04B3u, 0x04B3u}, {0x04B5u, 0x04B5u},
    {0x04B7u, 0x04B7u}, {0x04B9u, 0x04B9u}, {0x04BBu, 0x04BBu}, {0x04BDu, 0x04BDu},
    {0x04BFu, 0x04BFu}, {0x04C2u, 0x04C2u}, {0x04C4u, 0x04C4u}, {0x04C6u, 0x04C6u},
    {0x04C8u, 0x04C8u}, {0x04CAu, 0x04CAu}, {0x04CCu, 0x04CCu}, {0x04CEu, 0x04CFu},
    {0x04D1u, 0x04D1u}, {0x04D3u, 0x04D3u}, {0x04D5u, 0x04D5u}, {0x04D7u, 0x04D7u},
    {0x04D9u, 0x04D9u}, {0x04DBu, 0x04DBu}, {0x04DDu, 0x04DDu}, {0x04DFu, 0x04DFu},
    {0x04E1u, 0x04E1u}, {0x04E3u, 0x04E3u}, {0x04E5u, 0x04E5u}, {0x04E7u, 0x04E7u},
    {0x04E9u, 0x04E9u}, {0x04EBu, 0x04EBu}, {0x04EDu, 0x04EDu}, {0x04EFu, 0x04EFu},
    {0x04F1u, 0x04F1u}, {0x04F3u, 0x04F3u}, {0x04F5u, 0x04F5u}, {0x04F7u, 0x04F7u},
    {0x04F9u, 0x04F9u}, {0x04FBu, 0x04FBu}, {0x04FDu, 0x04FDu}, {0x04FFu, 0x04FFu},
    {0x0501u, 0x0501u}, {0x0503u, 0x0503u}, {0x0505u, 0x0505u}, {0x0507u, 0x0507u},
    {0x0509u, 0x0509u}, {0x050Bu, 0x050Bu}, {0x050Du, 0x050Du}, {0x050Fu, 0x050Fu},
    {0x0511u, 0x0511u}, {0x0513u, 0x0513u}, {0x0515u, 0x0515u}, {0x0517u, 0x0517u},
    {0x0519u, 0x0519u}, {0x051Bu, 0x051Bu}, {0x051Du, 0x051Du}, {0x051Fu, 0x051Fu},
    {0x0521u, 0x0521u}, {0x0523u, 0x0523u}, {0x0525u, 0x0525u}, {0x0527u, 0x0527u},
    {0x0529u, 0x0529u}, {0x052Bu, 0x052Bu}, {0x052Du, 0x052Du}, {0x052Fu, 0x052Fu},
    {0x0560u, 0x0588u}, {0x10D0u, 0x10FAu}, {0x10FDu, 0x10FFu}, {0x13F8u, 0x13FDu},
    {0x1C80u, 0x1C88u}, {0x1C8Au, 0x1C8Au}, {0x1D00u, 0x1D2Bu}, {0x1D6Bu, 0x1D77u},
    {0x1D79u, 0x1D9Au}, {0x1E01u, 0x1E01u}, {0x1E03u, 0x1E03u}, {0x1E05u, 0x1E05u},
    {0x1E07u, 0x1E07u}, {0x1E09u, 0x1E09u}, {0x1E0Bu, 0x1E0Bu}, {0x1E0Du, 0x1E0Du},
    {0x1E0Fu, 0x1E0Fu}, {0x1E11u, 0x1E11u}, {0x1E13u, 0x1E13u}, {0x1E15u, 0x1E15u},
    {0x1E17u, 0x1E17u}, {0x1E19u, 0x1E19u}, {0x1E1Bu, 0x1E1Bu}, {0x1E1Du, 0x1E1Du},
    {0x1E1Fu, 0x1E1Fu}, {0x1E21u, 0x1E21u}, {0x1E23u, 0x1E23u}, {0x1E25u, 0x1E25u},
    {0x1E27u, 0x1E27u}, {0x1E29u, 0x1E29u}, {0x1E2Bu, 0x1E2Bu}, {0x1E2Du, 0x1E2Du},
    {0x1E2Fu, 0x1E2Fu}, {0x1E31u, 0x1E31u}, {0x1E33u, 0x1E33u}, {0x1E35u, 0x1E35u},
    {0x1E37u, 0x1E37u}, {0x1E39u, 0x1E39u}, {0x1E3Bu, 0x1E3Bu}, {0x1E3Du, 0x1E3Du},
    {0x1E3Fu, 0x1E3Fu}, {0x1E41u, 0x1E41u}, {0x1E43u, 0x1E43u}, {0x1E45u, 0x1E45u},
    {0x1E47u, 0x1E47u}, {0x1E49u, 0x1E49u}, {0x1E4Bu, 0x1E4Bu}, {0x1E4Du, 0x1E4Du},
    {0x1E4Fu, 0x1E4Fu}, {0x1E51u, 0x1E51u}, {0x1E53u, 0x1E53u}, {0x1E55u, 0x1E55u},
    {0x1E57u, 0x1E57u}, {0x1E59u, 0x1E59u}, {0x1E5Bu, 0x1E5Bu}, {0x1E5Du, 0x1E5Du},
    {0x1E5Fu, 0x1E5Fu}, {0x1E61u, 0x1E61u}, {0x1E63u, 0x1E63u}, {0x1E65u, 0x1E65u},
    {0x1E67u, 0x1E67u}, {0x1E69u, 0x1E69u}, {0x1E6Bu, 0x1E6Bu}, {0x1E6Du, 0x1E6Du},
    {0x1E6Fu, 0x1E6Fu}, {0x1E71u, 0x1E71u}, {0x1E73u, 0x1E73u}, {0x1E75u, 0x1E75u},
    {0x1E77u, 0x1E77u}, {0x1E79u, 0x1E79u}, {0x1E7Bu, 0x1E7Bu}, {0x1E7Du, 0x1E7Du},
    {0x1E7Fu, 0x1E7Fu}, {0x1E81u, 0x1E81u}, {0x1E83u, 0x1E83u}, {0x1E85u, 0x1E85u},
    {0x1E87u, 0x1E87u}, {0x1E89u, 0x1E89u}, {0x1E8Bu, 0x1E8Bu}, {0x1E8Du, 0x1E8Du},
    {0x1E8Fu, 0x1E8Fu}, {0x1E91u, 0x1E91u}, {0x1E93u, 0x1E93u}, {0x1E95u, 0x1E9Du},
    {0x1E9Fu, 0x1E9Fu}, {0x1EA1u, 0x1EA1u}, {0x1EA3u, 0x1EA3u}, {0x1EA5u, 0x1EA5u},
    {0x1EA7u, 0x1EA7u}, {0x1EA9u, 0x1EA9u}, {0x1EABu, 0x1EABu}, {0x1EADu, 0x1EADu},
    {0x1EAFu, 0x1EAFu}, {0x1EB1u, 0x1EB1u}, {0x1EB3u, 0x1EB3u}, {0x1EB5u, 0x1EB5u},
    {0x1EB7u, 0x1EB7u}, {0x1EB9u, 0x1EB9u}, {0x1EBBu, 0x1EBBu}, {0x1EBDu, 0x1EBDu},
    {0x1EBFu, 0x1EBFu}, {0x1EC1u, 0x1EC1u}, {0x1EC3u, 0x1EC3u}, {0x1EC5u, 0x1EC5u},
    {0x1EC7u, 0x1EC7u}, {0x1EC9u, 0x1EC9u}, {0x1ECBu, 0x1ECBu}, {0x1ECDu, 0x1ECDu},
    {0x1ECFu, 0x1ECFu}, {0x1ED1u, 0x1ED1u}, {0x1ED3u, 0x1ED3u}, {0x1ED5u, 0x1ED5u},
    {0x1ED7u, 0x1ED7u}, {0x1ED9u, 0x1ED9u}, {0x1EDBu, 0x1EDBu}, {0x1EDDu, 0x1EDDu},
    {0x1EDFu, 0x1EDFu}, {0x1EE1u, 0x1EE1u}, {0x1EE3u, 0x1EE3u}, {0x1EE5u, 0x1EE5u},
    {0x1EE7u, 0x1EE7u}, {0x1EE9u, 0x1EE9u}, {0x1EEBu, 0x1EEBu}, {0x1EEDu, 0x1EEDu},
    {0x1EEFu, 0x1EEFu}, {0x1EF1u, 0x1EF1u}, {0x1EF3u, 0x1EF3u}, {0x1EF5u, 0x1EF5u},
    {0x1EF7u, 0x1EF7u}, {0x1EF9u, 0x1EF9u}, {0x1EFBu, 0x1EFBu}, {0x1EFDu, 0x1EFDu},
    {0x1EFFu, 0x1F07u}, {0x1F10u, 0x1F15u}, {0x1F20u, 0x1F27u}, {0x1F30u, 0x1F37u},
    {0x1F40u, 0x1F45u}, {0x1F50u, 0x1F57u}, {0x1F60u, 0x1F67u}, {0x1F70u, 0x1F7Du},
    {0x1F80u, 0x1F87u}, {0x1F90u, 0x1F97u}, {0x1FA0u, 0x1FA7u}, {0x1FB0u, 0x1FB4u},
    {0x1FB6u, 0x1FB7u}, {0x1FBEu, 0x1FBEu}, {0x1FC2u, 0x1FC4u}, {0x1FC6u, 0x1FC7u},
    {0x1FD0u, 0x1FD3u}, {0x1FD6u, 0x1FD7u}, {0x1FE0u, 0x1FE7u}, {0x1FF2u, 0x1FF4u},
    {0x1FF6u, 0x1FF7u}, {0x210Au, 0x210Au}, {0x210Eu, 0x210Fu}, {0x2113u, 0x2113u},
    {0x212Fu, 0x212Fu}, {0x2134u, 0x2134u}, {0x2139u, 0x2139u}, {0x213Cu, 0x213Du},
    {0x2146u, 0x2149u}, {0x214Eu, 0x214Eu}, {0x2184u, 0x2184u}, {0x2C30u, 0x2C5Fu},
    {0x2C61u, 0x2C61u}, {0x2C65u, 0x2C66u}, {0x2C68u, 0x2C68u}, {0x2C6Au, 0x2C6Au},
    {0x2C6Cu, 0x2C6Cu}, {0x2C71u, 0x2C71u}, {0x2C73u, 0x2C74u}, {0x2C76u, 0x2C7Bu},
    {0x2C81u, 0x2C81u}, {0x2C83u, 0x2C83u}, {0x2C85u, 0x2C85u}, {0x2C87u, 0x2C87u},
    {0x2C89u, 0x2C89u}, {0x2C8Bu, 0x2C8Bu}, {0x2C8Du, 0x2C8Du}, {0x2C8Fu, 0x2C8Fu},
    {0x2C91u, 0x2C91u}, {0x2C93u, 0x2C93u}, {0x2C95u, 0x2C95u}, {0x2C97u, 0x2C97u},
    {0x2C99u, 0x2C99u}, {0x2C9Bu, 0x2C9Bu}, {0x2C9Du, 0x2C9Du}, {0x2C9Fu, 0x2C9Fu},
    {0x2CA1u, 0x2CA1u}, {0x2CA3u, 0x2CA3u}, {0x2CA5u, 0x2CA5u}, {0x2CA7u, 0x2CA7u},
    {0x2CA9u, 0x2CA9u}, {0x2CABu, 0x2CABu}, {0x2CADu, 0x2CADu}, {0x2CAFu, 0x2CAFu},
    {0x2CB1u, 0x2CB1u}, {0x2CB3u, 0x2CB3u}, {0x2CB5u, 0x2CB5u}, {0x2CB7u, 0x2CB7u},
    {0x2CB9u, 0x2CB9u}, {0x2CBBu, 0x2CBBu}, {0x2CBDu, 0x2CBDu}, {0x2CBFu, 0x2CBFu},
    {0x2CC1u, 0x2CC1u}, {0x2CC3u, 0x2CC3u}, {0x2CC5u, 0x2CC5u}, {0x2CC7u, 0x2CC7u},
    {0x2CC9u, 0x2CC9u}, {0x2CCBu, 0x2CCBu}, {0x2CCDu, 0x2CCDu}, {0x2CCFu, 0x2CCFu},
    {0x2CD1u, 0x2CD1u}, {0x2CD3u, 0x2CD3u}, {0x2CD5u, 0x2CD5u}, {0x2CD7u, 0x2CD7u},
    {0x2CD9u, 0x2CD9u}, {0x2CDBu, 0x2CDBu}, {0x2CDDu, 0x2CDDu}, {0x2CDFu, 0x2CDFu},
    {0x2CE1u, 0x2CE1u}, {0x2CE3u, 0x2CE4u}, {0x2CECu, 0x2CECu}, {0x2CEEu, 0x2CEEu},
    {0x2CF3u, 0x2CF3u}, {0x2D00u, 0x2D25u}, {0x2D27u, 0x2D27u}, {0x2D2Du, 0x2D2Du},
    {0xA641u, 0xA641u}, {0xA643u, 0xA643u}, {0xA645u, 0xA645u}, {0xA647u, 0xA647u},
    {0xA649u, 0xA649u}, {0xA64Bu, 0xA64Bu}, {0xA64Du, 0xA64Du}, {0xA64Fu, 0xA64Fu},
    {0xA651u, 0xA651u}, {0xA653u, 0xA653u}, {0xA655u, 0xA655u}, {0xA657u, 0xA657u},
    {0xA659u, 0xA659u}, {0xA65Bu, 0xA65Bu}, {0xA65Du, 0xA65Du}, {0xA65Fu, 0xA65Fu},
    {0xA661u, 0xA661u}, {0xA663u, 0xA663u}, {0xA665u, 0xA665u}, {0xA667u, 0xA667u},
    {0xA669u, 0xA669u}, {0xA66Bu, 0xA66Bu}, {0xA66Du, 0xA66Du}, {0xA681u, 0xA681u},
    {0xA683u, 0xA683u}, {0xA685u, 0xA685u}, {0xA687u, 0xA687u}, {0xA689u, 0xA689u},
    {0xA68Bu, 0xA68Bu}, {0xA68Du, 0xA68Du}, {0xA68Fu, 0xA68Fu}, {0xA691u, 0xA691u},
    {0xA693u, 0xA693u}, {0xA695u, 0xA695u}, {0xA697u, 0xA697u}, {0xA699u, 0xA699u},
    {0xA69Bu, 0xA69Bu}, {0xA723u, 0xA723u}, {0xA725u, 0xA725u}, {0xA727u, 0xA727u},
    {0xA729u, 0xA729u}, {0xA72Bu, 0xA72Bu}, {0xA72Du, 0xA72Du}, {0xA72Fu, 0xA731u},
    {0xA733u, 0xA733u}, {0xA735u, 0xA735u}, {0xA737u, 0xA737u}, {0xA739u, 0xA739u},
    {0xA73Bu, 0xA73Bu}, {0xA73Du, 0xA73Du}, {0xA73Fu, 0xA73Fu}, {0xA741u, 0xA741u},
    {0xA743u, 0xA743u}, {0xA745u, 0xA745u}, {0xA747u, 0xA747u}, {0xA749u, 0xA749u},
    {0xA74Bu, 0xA74Bu}, {0xA74Du, 0xA74Du}, {0xA74Fu, 0xA74Fu}, {0xA751u, 0xA751u},
    {0xA753u, 0xA753u}, {0xA755u, 0xA755u}, {0xA757u, 0xA757u}, {0xA759u, 0xA759u},
    {0xA75Bu, 0xA75Bu}, {0xA75Du, 0xA75Du}, {0xA75Fu, 0xA75Fu}, {0xA761u, 0xA761u},
    {0xA763u, 0xA763u}, {0xA765u, 0xA765u}, {0xA767u, 0xA767u}, {0xA769u, 0xA769u},
    {0xA76Bu, 0xA76Bu}, {0xA76Du, 0xA76Du}, {0xA76Fu, 0xA76Fu}, {0xA771u, 0xA778u},
    {0xA77Au, 0xA77Au}, {0xA77Cu, 0xA77Cu}, {0xA77Fu, 0xA77Fu}, {0xA781u, 0xA781u},
    {0xA783u, 0xA783u}, {0xA785u, 0xA785u}, {0xA787u, 0xA787u}, {0xA78Cu, 0xA78Cu},
    {0xA78Eu, 0xA78Eu}, {0xA791u, 0xA791u}, {0xA793u, 0xA795u}, {0xA797u, 0xA797u},
    {0xA799u, 0xA799u}, {0xA79Bu, 0xA79Bu}, {0xA79Du, 0xA79Du}, {0xA79Fu, 0xA79Fu},
    {0xA7A1u, 0xA7A1u}, {0xA7A3u, 0xA7A3u}, {0xA7A5u, 0xA7A5u}, {0xA7A7u, 0xA7A7u},
    {0xA7A9u, 0xA7A9u}, {0xA7AFu, 0xA7AFu}, {0xA7B5u, 0xA7B5u}, {0xA7B7u, 0xA7B7u},
    {0xA7B9u, 0xA7B9u}, {0xA7BBu, 0xA7BBu}, {0xA7BDu, 0xA7BDu}, {0xA7BFu, 0xA7BFu},
    {0xA7C1u, 0xA7C1u}, {0xA7C3u, 0xA7C3u}, {0xA7C8u, 0xA7C8u}, {0xA7CAu, 0xA7CAu},
    {0xA7CDu, 0xA7CDu}, {0xA7D1u, 0xA7D1u}, {0xA7D3u, 0xA7D3u}, {0xA7D5u, 0xA7D5u},
    {0xA7D7u, 0xA7D7u}, {0xA7D9u, 0xA7D9u}, {0xA7DBu, 0xA7DBu}, {0xA7F6u, 0xA7F6u},
    {0xA7FAu, 0xA7FAu}, {0xAB30u, 0xAB5Au}, {0xAB60u, 0xAB68u}, {0xAB70u, 0xABBFu},
    {0xFB00u, 0xFB06u}, {0xFB13u, 0xFB17u}, {0xFF41u, 0xFF5Au}, {0x10428u, 0x1044Fu},
    {0x104D8u, 0x104FBu}, {0x10597u, 0x105A1u}, {0x105A3u, 0x105B1u}, {0x105B3u, 0x105B9u},
    {0x105BBu, 0x105BCu}, {0x10CC0u, 0x10CF2u}, {0x10D70u, 0x10D85u}, {0x118C0u, 0x118DFu},
    {0x16E60u, 0x16E7Fu}, {0x1D41Au, 0x1D433u}, {0x1D44Eu, 0x1D454u}, {0x1D456u, 0x1D467u},
    {0x1D482u, 0x1D49Bu}, {0x1D4B6u, 0x1D4B9u}, {0x1D4BBu, 0x1D4BBu}, {0x1D4BDu, 0x1D4C3u},
    {0x1D4C5u, 0x1D4CFu}, {0x1D4EAu, 0x1D503u}, {0x1D51Eu, 0x1D537u}, {0x1D552u, 0x1D56Bu},
    {0x1D586u, 0x1D59Fu}, {0x1D5BAu, 0x1D5D3u}, {0x1D5EEu, 0x1D607u}, {0x1D622u, 0x1D63Bu},
    {0x1D656u, 0x1D66Fu}, {0x1D68Au, 0x1D6A5u}, {0x1D6C2u, 0x1D6DAu}, {0x1D6DCu, 0x1D6E1u},
    {0x1D6FCu, 0x1D714u}, {0x1D716u, 0x1D71Bu}, {0x1D736u, 0x1D74Eu}, {0x1D750u, 0x1D755u},
    {0x1D770u, 0x1D788u}, {0x1D78Au, 0x1D78Fu}, {0x1D7AAu, 0x1D7C2u}, {0x1D7C4u, 0x1D7C9u},
    {0x1D7CBu, 0x1D7CBu}, {0x1DF00u, 0x1DF09u}, {0x1DF0Bu, 0x1DF1Eu}, {0x1DF25u, 0x1DF2Au},
    {0x1E922u, 0x1E943u},
};

// Unicode 16.0.0 \p{M} for cp >= 0x80 (321 ranges)
static constexpr CodepointRange kUnicodeMRanges[] = {
    {0x0300u, 0x036Fu}, {0x0483u, 0x0489u}, {0x0591u, 0x05BDu}, {0x05BFu, 0x05BFu},
    {0x05C1u, 0x05C2u}, {0x05C4u, 0x05C5u}, {0x05C7u, 0x05C7u}, {0x0610u, 0x061Au},
    {0x064Bu, 0x065Fu}, {0x0670u, 0x0670u}, {0x06D6u, 0x06DCu}, {0x06DFu, 0x06E4u},
    {0x06E7u, 0x06E8u}, {0x06EAu, 0x06EDu}, {0x0711u, 0x0711u}, {0x0730u, 0x074Au},
    {0x07A6u, 0x07B0u}, {0x07EBu, 0x07F3u}, {0x07FDu, 0x07FDu}, {0x0816u, 0x0819u},
    {0x081Bu, 0x0823u}, {0x0825u, 0x0827u}, {0x0829u, 0x082Du}, {0x0859u, 0x085Bu},
    {0x0897u, 0x089Fu}, {0x08CAu, 0x08E1u}, {0x08E3u, 0x0903u}, {0x093Au, 0x093Cu},
    {0x093Eu, 0x094Fu}, {0x0951u, 0x0957u}, {0x0962u, 0x0963u}, {0x0981u, 0x0983u},
    {0x09BCu, 0x09BCu}, {0x09BEu, 0x09C4u}, {0x09C7u, 0x09C8u}, {0x09CBu, 0x09CDu},
    {0x09D7u, 0x09D7u}, {0x09E2u, 0x09E3u}, {0x09FEu, 0x09FEu}, {0x0A01u, 0x0A03u},
    {0x0A3Cu, 0x0A3Cu}, {0x0A3Eu, 0x0A42u}, {0x0A47u, 0x0A48u}, {0x0A4Bu, 0x0A4Du},
    {0x0A51u, 0x0A51u}, {0x0A70u, 0x0A71u}, {0x0A75u, 0x0A75u}, {0x0A81u, 0x0A83u},
    {0x0ABCu, 0x0ABCu}, {0x0ABEu, 0x0AC5u}, {0x0AC7u, 0x0AC9u}, {0x0ACBu, 0x0ACDu},
    {0x0AE2u, 0x0AE3u}, {0x0AFAu, 0x0AFFu}, {0x0B01u, 0x0B03u}, {0x0B3Cu, 0x0B3Cu},
    {0x0B3Eu, 0x0B44u}, {0x0B47u, 0x0B48u}, {0x0B4Bu, 0x0B4Du}, {0x0B55u, 0x0B57u},
    {0x0B62u, 0x0B63u}, {0x0B82u, 0x0B82u}, {0x0BBEu, 0x0BC2u}, {0x0BC6u, 0x0BC8u},
    {0x0BCAu, 0x0BCDu}, {0x0BD7u, 0x0BD7u}, {0x0C00u, 0x0C04u}, {0x0C3Cu, 0x0C3Cu},
    {0x0C3Eu, 0x0C44u}, {0x0C46u, 0x0C48u}, {0x0C4Au, 0x0C4Du}, {0x0C55u, 0x0C56u},
    {0x0C62u, 0x0C63u}, {0x0C81u, 0x0C83u}, {0x0CBCu, 0x0CBCu}, {0x0CBEu, 0x0CC4u},
    {0x0CC6u, 0x0CC8u}, {0x0CCAu, 0x0CCDu}, {0x0CD5u, 0x0CD6u}, {0x0CE2u, 0x0CE3u},
    {0x0CF3u, 0x0CF3u}, {0x0D00u, 0x0D03u}, {0x0D3Bu, 0x0D3Cu}, {0x0D3Eu, 0x0D44u},
    {0x0D46u, 0x0D48u}, {0x0D4Au, 0x0D4Du}, {0x0D57u, 0x0D57u}, {0x0D62u, 0x0D63u},
    {0x0D81u, 0x0D83u}, {0x0DCAu, 0x0DCAu}, {0x0DCFu, 0x0DD4u}, {0x0DD6u, 0x0DD6u},
    {0x0DD8u, 0x0DDFu}, {0x0DF2u, 0x0DF3u}, {0x0E31u, 0x0E31u}, {0x0E34u, 0x0E3Au},
    {0x0E47u, 0x0E4Eu}, {0x0EB1u, 0x0EB1u}, {0x0EB4u, 0x0EBCu}, {0x0EC8u, 0x0ECEu},
    {0x0F18u, 0x0F19u}, {0x0F35u, 0x0F35u}, {0x0F37u, 0x0F37u}, {0x0F39u, 0x0F39u},
    {0x0F3Eu, 0x0F3Fu}, {0x0F71u, 0x0F84u}, {0x0F86u, 0x0F87u}, {0x0F8Du, 0x0F97u},
    {0x0F99u, 0x0FBCu}, {0x0FC6u, 0x0FC6u}, {0x102Bu, 0x103Eu}, {0x1056u, 0x1059u},
    {0x105Eu, 0x1060u}, {0x1062u, 0x1064u}, {0x1067u, 0x106Du}, {0x1071u, 0x1074u},
    {0x1082u, 0x108Du}, {0x108Fu, 0x108Fu}, {0x109Au, 0x109Du}, {0x135Du, 0x135Fu},
    {0x1712u, 0x1715u}, {0x1732u, 0x1734u}, {0x1752u, 0x1753u}, {0x1772u, 0x1773u},
    {0x17B4u, 0x17D3u}, {0x17DDu, 0x17DDu}, {0x180Bu, 0x180Du}, {0x180Fu, 0x180Fu},
    {0x1885u, 0x1886u}, {0x18A9u, 0x18A9u}, {0x1920u, 0x192Bu}, {0x1930u, 0x193Bu},
    {0x1A17u, 0x1A1Bu}, {0x1A55u, 0x1A5Eu}, {0x1A60u, 0x1A7Cu}, {0x1A7Fu, 0x1A7Fu},
    {0x1AB0u, 0x1ACEu}, {0x1B00u, 0x1B04u}, {0x1B34u, 0x1B44u}, {0x1B6Bu, 0x1B73u},
    {0x1B80u, 0x1B82u}, {0x1BA1u, 0x1BADu}, {0x1BE6u, 0x1BF3u}, {0x1C24u, 0x1C37u},
    {0x1CD0u, 0x1CD2u}, {0x1CD4u, 0x1CE8u}, {0x1CEDu, 0x1CEDu}, {0x1CF4u, 0x1CF4u},
    {0x1CF7u, 0x1CF9u}, {0x1DC0u, 0x1DFFu}, {0x20D0u, 0x20F0u}, {0x2CEFu, 0x2CF1u},
    {0x2D7Fu, 0x2D7Fu}, {0x2DE0u, 0x2DFFu}, {0x302Au, 0x302Fu}, {0x3099u, 0x309Au},
    {0xA66Fu, 0xA672u}, {0xA674u, 0xA67Du}, {0xA69Eu, 0xA69Fu}, {0xA6F0u, 0xA6F1u},
    {0xA802u, 0xA802u}, {0xA806u, 0xA806u}, {0xA80Bu, 0xA80Bu}, {0xA823u, 0xA827u},
    {0xA82Cu, 0xA82Cu}, {0xA880u, 0xA881u}, {0xA8B4u, 0xA8C5u}, {0xA8E0u, 0xA8F1u},
    {0xA8FFu, 0xA8FFu}, {0xA926u, 0xA92Du}, {0xA947u, 0xA953u}, {0xA980u, 0xA983u},
    {0xA9B3u, 0xA9C0u}, {0xA9E5u, 0xA9E5u}, {0xAA29u, 0xAA36u}, {0xAA43u, 0xAA43u},
    {0xAA4Cu, 0xAA4Du}, {0xAA7Bu, 0xAA7Du}, {0xAAB0u, 0xAAB0u}, {0xAAB2u, 0xAAB4u},
    {0xAAB7u, 0xAAB8u}, {0xAABEu, 0xAABFu}, {0xAAC1u, 0xAAC1u}, {0xAAEBu, 0xAAEFu},
    {0xAAF5u, 0xAAF6u}, {0xABE3u, 0xABEAu}, {0xABECu, 0xABEDu}, {0xFB1Eu, 0xFB1Eu},
    {0xFE00u, 0xFE0Fu}, {0xFE20u, 0xFE2Fu}, {0x101FDu, 0x101FDu}, {0x102E0u, 0x102E0u},
    {0x10376u, 0x1037Au}, {0x10A01u, 0x10A03u}, {0x10A05u, 0x10A06u}, {0x10A0Cu, 0x10A0Fu},
    {0x10A38u, 0x10A3Au}, {0x10A3Fu, 0x10A3Fu}, {0x10AE5u, 0x10AE6u}, {0x10D24u, 0x10D27u},
    {0x10D69u, 0x10D6Du}, {0x10EABu, 0x10EACu}, {0x10EFCu, 0x10EFFu}, {0x10F46u, 0x10F50u},
    {0x10F82u, 0x10F85u}, {0x11000u, 0x11002u}, {0x11038u, 0x11046u}, {0x11070u, 0x11070u},
    {0x11073u, 0x11074u}, {0x1107Fu, 0x11082u}, {0x110B0u, 0x110BAu}, {0x110C2u, 0x110C2u},
    {0x11100u, 0x11102u}, {0x11127u, 0x11134u}, {0x11145u, 0x11146u}, {0x11173u, 0x11173u},
    {0x11180u, 0x11182u}, {0x111B3u, 0x111C0u}, {0x111C9u, 0x111CCu}, {0x111CEu, 0x111CFu},
    {0x1122Cu, 0x11237u}, {0x1123Eu, 0x1123Eu}, {0x11241u, 0x11241u}, {0x112DFu, 0x112EAu},
    {0x11300u, 0x11303u}, {0x1133Bu, 0x1133Cu}, {0x1133Eu, 0x11344u}, {0x11347u, 0x11348u},
    {0x1134Bu, 0x1134Du}, {0x11357u, 0x11357u}, {0x11362u, 0x11363u}, {0x11366u, 0x1136Cu},
    {0x11370u, 0x11374u}, {0x113B8u, 0x113C0u}, {0x113C2u, 0x113C2u}, {0x113C5u, 0x113C5u},
    {0x113C7u, 0x113CAu}, {0x113CCu, 0x113D0u}, {0x113D2u, 0x113D2u}, {0x113E1u, 0x113E2u},
    {0x11435u, 0x11446u}, {0x1145Eu, 0x1145Eu}, {0x114B0u, 0x114C3u}, {0x115AFu, 0x115B5u},
    {0x115B8u, 0x115C0u}, {0x115DCu, 0x115DDu}, {0x11630u, 0x11640u}, {0x116ABu, 0x116B7u},
    {0x1171Du, 0x1172Bu}, {0x1182Cu, 0x1183Au}, {0x11930u, 0x11935u}, {0x11937u, 0x11938u},
    {0x1193Bu, 0x1193Eu}, {0x11940u, 0x11940u}, {0x11942u, 0x11943u}, {0x119D1u, 0x119D7u},
    {0x119DAu, 0x119E0u}, {0x119E4u, 0x119E4u}, {0x11A01u, 0x11A0Au}, {0x11A33u, 0x11A39u},
    {0x11A3Bu, 0x11A3Eu}, {0x11A47u, 0x11A47u}, {0x11A51u, 0x11A5Bu}, {0x11A8Au, 0x11A99u},
    {0x11C2Fu, 0x11C36u}, {0x11C38u, 0x11C3Fu}, {0x11C92u, 0x11CA7u}, {0x11CA9u, 0x11CB6u},
    {0x11D31u, 0x11D36u}, {0x11D3Au, 0x11D3Au}, {0x11D3Cu, 0x11D3Du}, {0x11D3Fu, 0x11D45u},
    {0x11D47u, 0x11D47u}, {0x11D8Au, 0x11D8Eu}, {0x11D90u, 0x11D91u}, {0x11D93u, 0x11D97u},
    {0x11EF3u, 0x11EF6u}, {0x11F00u, 0x11F01u}, {0x11F03u, 0x11F03u}, {0x11F34u, 0x11F3Au},
    {0x11F3Eu, 0x11F42u}, {0x11F5Au, 0x11F5Au}, {0x13440u, 0x13440u}, {0x13447u, 0x13455u},
    {0x1611Eu, 0x1612Fu}, {0x16AF0u, 0x16AF4u}, {0x16B30u, 0x16B36u}, {0x16F4Fu, 0x16F4Fu},
    {0x16F51u, 0x16F87u}, {0x16F8Fu, 0x16F92u}, {0x16FE4u, 0x16FE4u}, {0x16FF0u, 0x16FF1u},
    {0x1BC9Du, 0x1BC9Eu}, {0x1CF00u, 0x1CF2Du}, {0x1CF30u, 0x1CF46u}, {0x1D165u, 0x1D169u},
    {0x1D16Du, 0x1D172u}, {0x1D17Bu, 0x1D182u}, {0x1D185u, 0x1D18Bu}, {0x1D1AAu, 0x1D1ADu},
    {0x1D242u, 0x1D244u}, {0x1DA00u, 0x1DA36u}, {0x1DA3Bu, 0x1DA6Cu}, {0x1DA75u, 0x1DA75u},
    {0x1DA84u, 0x1DA84u}, {0x1DA9Bu, 0x1DA9Fu}, {0x1DAA1u, 0x1DAAFu}, {0x1E000u, 0x1E006u},
    {0x1E008u, 0x1E018u}, {0x1E01Bu, 0x1E021u}, {0x1E023u, 0x1E024u}, {0x1E026u, 0x1E02Au},
    {0x1E08Fu, 0x1E08Fu}, {0x1E130u, 0x1E136u}, {0x1E2AEu, 0x1E2AEu}, {0x1E2ECu, 0x1E2EFu},
    {0x1E4ECu, 0x1E4EFu}, {0x1E5EEu, 0x1E5EFu}, {0x1E8D0u, 0x1E8D6u}, {0x1E944u, 0x1E94Au},
    {0xE0100u, 0xE01EFu},
};

// Unicode 16.0.0 (\p{P} | \p{S}) for cp >= 0x80 (345 ranges, used by Hy4.1 pre-tokenization)
static constexpr CodepointRange kUnicodePsRanges[] = {
    {0x00A1u, 0x00A9u}, {0x00ABu, 0x00ACu}, {0x00AEu, 0x00B1u}, {0x00B4u, 0x00B4u},
    {0x00B6u, 0x00B8u}, {0x00BBu, 0x00BBu}, {0x00BFu, 0x00BFu}, {0x00D7u, 0x00D7u},
    {0x00F7u, 0x00F7u}, {0x02C2u, 0x02C5u}, {0x02D2u, 0x02DFu}, {0x02E5u, 0x02EBu},
    {0x02EDu, 0x02EDu}, {0x02EFu, 0x02FFu}, {0x0375u, 0x0375u}, {0x037Eu, 0x037Eu},
    {0x0384u, 0x0385u}, {0x0387u, 0x0387u}, {0x03F6u, 0x03F6u}, {0x0482u, 0x0482u},
    {0x055Au, 0x055Fu}, {0x0589u, 0x058Au}, {0x058Du, 0x058Fu}, {0x05BEu, 0x05BEu},
    {0x05C0u, 0x05C0u}, {0x05C3u, 0x05C3u}, {0x05C6u, 0x05C6u}, {0x05F3u, 0x05F4u},
    {0x0606u, 0x060Fu}, {0x061Bu, 0x061Bu}, {0x061Du, 0x061Fu}, {0x066Au, 0x066Du},
    {0x06D4u, 0x06D4u}, {0x06DEu, 0x06DEu}, {0x06E9u, 0x06E9u}, {0x06FDu, 0x06FEu},
    {0x0700u, 0x070Du}, {0x07F6u, 0x07F9u}, {0x07FEu, 0x07FFu}, {0x0830u, 0x083Eu},
    {0x085Eu, 0x085Eu}, {0x0888u, 0x0888u}, {0x0964u, 0x0965u}, {0x0970u, 0x0970u},
    {0x09F2u, 0x09F3u}, {0x09FAu, 0x09FBu}, {0x09FDu, 0x09FDu}, {0x0A76u, 0x0A76u},
    {0x0AF0u, 0x0AF1u}, {0x0B70u, 0x0B70u}, {0x0BF3u, 0x0BFAu}, {0x0C77u, 0x0C77u},
    {0x0C7Fu, 0x0C7Fu}, {0x0C84u, 0x0C84u}, {0x0D4Fu, 0x0D4Fu}, {0x0D79u, 0x0D79u},
    {0x0DF4u, 0x0DF4u}, {0x0E3Fu, 0x0E3Fu}, {0x0E4Fu, 0x0E4Fu}, {0x0E5Au, 0x0E5Bu},
    {0x0F01u, 0x0F17u}, {0x0F1Au, 0x0F1Fu}, {0x0F34u, 0x0F34u}, {0x0F36u, 0x0F36u},
    {0x0F38u, 0x0F38u}, {0x0F3Au, 0x0F3Du}, {0x0F85u, 0x0F85u}, {0x0FBEu, 0x0FC5u},
    {0x0FC7u, 0x0FCCu}, {0x0FCEu, 0x0FDAu}, {0x104Au, 0x104Fu}, {0x109Eu, 0x109Fu},
    {0x10FBu, 0x10FBu}, {0x1360u, 0x1368u}, {0x1390u, 0x1399u}, {0x1400u, 0x1400u},
    {0x166Du, 0x166Eu}, {0x169Bu, 0x169Cu}, {0x16EBu, 0x16EDu}, {0x1735u, 0x1736u},
    {0x17D4u, 0x17D6u}, {0x17D8u, 0x17DBu}, {0x1800u, 0x180Au}, {0x1940u, 0x1940u},
    {0x1944u, 0x1945u}, {0x19DEu, 0x19FFu}, {0x1A1Eu, 0x1A1Fu}, {0x1AA0u, 0x1AA6u},
    {0x1AA8u, 0x1AADu}, {0x1B4Eu, 0x1B4Fu}, {0x1B5Au, 0x1B6Au}, {0x1B74u, 0x1B7Fu},
    {0x1BFCu, 0x1BFFu}, {0x1C3Bu, 0x1C3Fu}, {0x1C7Eu, 0x1C7Fu}, {0x1CC0u, 0x1CC7u},
    {0x1CD3u, 0x1CD3u}, {0x1FBDu, 0x1FBDu}, {0x1FBFu, 0x1FC1u}, {0x1FCDu, 0x1FCFu},
    {0x1FDDu, 0x1FDFu}, {0x1FEDu, 0x1FEFu}, {0x1FFDu, 0x1FFEu}, {0x2010u, 0x2027u},
    {0x2030u, 0x205Eu}, {0x207Au, 0x207Eu}, {0x208Au, 0x208Eu}, {0x20A0u, 0x20C0u},
    {0x2100u, 0x2101u}, {0x2103u, 0x2106u}, {0x2108u, 0x2109u}, {0x2114u, 0x2114u},
    {0x2116u, 0x2118u}, {0x211Eu, 0x2123u}, {0x2125u, 0x2125u}, {0x2127u, 0x2127u},
    {0x2129u, 0x2129u}, {0x212Eu, 0x212Eu}, {0x213Au, 0x213Bu}, {0x2140u, 0x2144u},
    {0x214Au, 0x214Du}, {0x214Fu, 0x214Fu}, {0x218Au, 0x218Bu}, {0x2190u, 0x2429u},
    {0x2440u, 0x244Au}, {0x249Cu, 0x24E9u}, {0x2500u, 0x2775u}, {0x2794u, 0x2B73u},
    {0x2B76u, 0x2B95u}, {0x2B97u, 0x2BFFu}, {0x2CE5u, 0x2CEAu}, {0x2CF9u, 0x2CFCu},
    {0x2CFEu, 0x2CFFu}, {0x2D70u, 0x2D70u}, {0x2E00u, 0x2E2Eu}, {0x2E30u, 0x2E5Du},
    {0x2E80u, 0x2E99u}, {0x2E9Bu, 0x2EF3u}, {0x2F00u, 0x2FD5u}, {0x2FF0u, 0x2FFFu},
    {0x3001u, 0x3004u}, {0x3008u, 0x3020u}, {0x3030u, 0x3030u}, {0x3036u, 0x3037u},
    {0x303Du, 0x303Fu}, {0x309Bu, 0x309Cu}, {0x30A0u, 0x30A0u}, {0x30FBu, 0x30FBu},
    {0x3190u, 0x3191u}, {0x3196u, 0x319Fu}, {0x31C0u, 0x31E5u}, {0x31EFu, 0x31EFu},
    {0x3200u, 0x321Eu}, {0x322Au, 0x3247u}, {0x3250u, 0x3250u}, {0x3260u, 0x327Fu},
    {0x328Au, 0x32B0u}, {0x32C0u, 0x33FFu}, {0x4DC0u, 0x4DFFu}, {0xA490u, 0xA4C6u},
    {0xA4FEu, 0xA4FFu}, {0xA60Du, 0xA60Fu}, {0xA673u, 0xA673u}, {0xA67Eu, 0xA67Eu},
    {0xA6F2u, 0xA6F7u}, {0xA700u, 0xA716u}, {0xA720u, 0xA721u}, {0xA789u, 0xA78Au},
    {0xA828u, 0xA82Bu}, {0xA836u, 0xA839u}, {0xA874u, 0xA877u}, {0xA8CEu, 0xA8CFu},
    {0xA8F8u, 0xA8FAu}, {0xA8FCu, 0xA8FCu}, {0xA92Eu, 0xA92Fu}, {0xA95Fu, 0xA95Fu},
    {0xA9C1u, 0xA9CDu}, {0xA9DEu, 0xA9DFu}, {0xAA5Cu, 0xAA5Fu}, {0xAA77u, 0xAA79u},
    {0xAADEu, 0xAADFu}, {0xAAF0u, 0xAAF1u}, {0xAB5Bu, 0xAB5Bu}, {0xAB6Au, 0xAB6Bu},
    {0xABEBu, 0xABEBu}, {0xFB29u, 0xFB29u}, {0xFBB2u, 0xFBC2u}, {0xFD3Eu, 0xFD4Fu},
    {0xFDCFu, 0xFDCFu}, {0xFDFCu, 0xFDFFu}, {0xFE10u, 0xFE19u}, {0xFE30u, 0xFE52u},
    {0xFE54u, 0xFE66u}, {0xFE68u, 0xFE6Bu}, {0xFF01u, 0xFF0Fu}, {0xFF1Au, 0xFF20u},
    {0xFF3Bu, 0xFF40u}, {0xFF5Bu, 0xFF65u}, {0xFFE0u, 0xFFE6u}, {0xFFE8u, 0xFFEEu},
    {0xFFFCu, 0xFFFDu}, {0x10100u, 0x10102u}, {0x10137u, 0x1013Fu}, {0x10179u, 0x10189u},
    {0x1018Cu, 0x1018Eu}, {0x10190u, 0x1019Cu}, {0x101A0u, 0x101A0u}, {0x101D0u, 0x101FCu},
    {0x1039Fu, 0x1039Fu}, {0x103D0u, 0x103D0u}, {0x1056Fu, 0x1056Fu}, {0x10857u, 0x10857u},
    {0x10877u, 0x10878u}, {0x1091Fu, 0x1091Fu}, {0x1093Fu, 0x1093Fu}, {0x10A50u, 0x10A58u},
    {0x10A7Fu, 0x10A7Fu}, {0x10AC8u, 0x10AC8u}, {0x10AF0u, 0x10AF6u}, {0x10B39u, 0x10B3Fu},
    {0x10B99u, 0x10B9Cu}, {0x10D6Eu, 0x10D6Eu}, {0x10D8Eu, 0x10D8Fu}, {0x10EADu, 0x10EADu},
    {0x10F55u, 0x10F59u}, {0x10F86u, 0x10F89u}, {0x11047u, 0x1104Du}, {0x110BBu, 0x110BCu},
    {0x110BEu, 0x110C1u}, {0x11140u, 0x11143u}, {0x11174u, 0x11175u}, {0x111C5u, 0x111C8u},
    {0x111CDu, 0x111CDu}, {0x111DBu, 0x111DBu}, {0x111DDu, 0x111DFu}, {0x11238u, 0x1123Du},
    {0x112A9u, 0x112A9u}, {0x113D4u, 0x113D5u}, {0x113D7u, 0x113D8u}, {0x1144Bu, 0x1144Fu},
    {0x1145Au, 0x1145Bu}, {0x1145Du, 0x1145Du}, {0x114C6u, 0x114C6u}, {0x115C1u, 0x115D7u},
    {0x11641u, 0x11643u}, {0x11660u, 0x1166Cu}, {0x116B9u, 0x116B9u}, {0x1173Cu, 0x1173Fu},
    {0x1183Bu, 0x1183Bu}, {0x11944u, 0x11946u}, {0x119E2u, 0x119E2u}, {0x11A3Fu, 0x11A46u},
    {0x11A9Au, 0x11A9Cu}, {0x11A9Eu, 0x11AA2u}, {0x11B00u, 0x11B09u}, {0x11BE1u, 0x11BE1u},
    {0x11C41u, 0x11C45u}, {0x11C70u, 0x11C71u}, {0x11EF7u, 0x11EF8u}, {0x11F43u, 0x11F4Fu},
    {0x11FD5u, 0x11FF1u}, {0x11FFFu, 0x11FFFu}, {0x12470u, 0x12474u}, {0x12FF1u, 0x12FF2u},
    {0x16A6Eu, 0x16A6Fu}, {0x16AF5u, 0x16AF5u}, {0x16B37u, 0x16B3Fu}, {0x16B44u, 0x16B45u},
    {0x16D6Du, 0x16D6Fu}, {0x16E97u, 0x16E9Au}, {0x16FE2u, 0x16FE2u}, {0x1BC9Cu, 0x1BC9Cu},
    {0x1BC9Fu, 0x1BC9Fu}, {0x1CC00u, 0x1CCEFu}, {0x1CD00u, 0x1CEB3u}, {0x1CF50u, 0x1CFC3u},
    {0x1D000u, 0x1D0F5u}, {0x1D100u, 0x1D126u}, {0x1D129u, 0x1D164u}, {0x1D16Au, 0x1D16Cu},
    {0x1D183u, 0x1D184u}, {0x1D18Cu, 0x1D1A9u}, {0x1D1AEu, 0x1D1EAu}, {0x1D200u, 0x1D241u},
    {0x1D245u, 0x1D245u}, {0x1D300u, 0x1D356u}, {0x1D6C1u, 0x1D6C1u}, {0x1D6DBu, 0x1D6DBu},
    {0x1D6FBu, 0x1D6FBu}, {0x1D715u, 0x1D715u}, {0x1D735u, 0x1D735u}, {0x1D74Fu, 0x1D74Fu},
    {0x1D76Fu, 0x1D76Fu}, {0x1D789u, 0x1D789u}, {0x1D7A9u, 0x1D7A9u}, {0x1D7C3u, 0x1D7C3u},
    {0x1D800u, 0x1D9FFu}, {0x1DA37u, 0x1DA3Au}, {0x1DA6Du, 0x1DA74u}, {0x1DA76u, 0x1DA83u},
    {0x1DA85u, 0x1DA8Bu}, {0x1E14Fu, 0x1E14Fu}, {0x1E2FFu, 0x1E2FFu}, {0x1E5FFu, 0x1E5FFu},
    {0x1E95Eu, 0x1E95Fu}, {0x1ECACu, 0x1ECACu}, {0x1ECB0u, 0x1ECB0u}, {0x1ED2Eu, 0x1ED2Eu},
    {0x1EEF0u, 0x1EEF1u}, {0x1F000u, 0x1F02Bu}, {0x1F030u, 0x1F093u}, {0x1F0A0u, 0x1F0AEu},
    {0x1F0B1u, 0x1F0BFu}, {0x1F0C1u, 0x1F0CFu}, {0x1F0D1u, 0x1F0F5u}, {0x1F10Du, 0x1F1ADu},
    {0x1F1E6u, 0x1F202u}, {0x1F210u, 0x1F23Bu}, {0x1F240u, 0x1F248u}, {0x1F250u, 0x1F251u},
    {0x1F260u, 0x1F265u}, {0x1F300u, 0x1F6D7u}, {0x1F6DCu, 0x1F6ECu}, {0x1F6F0u, 0x1F6FCu},
    {0x1F700u, 0x1F776u}, {0x1F77Bu, 0x1F7D9u}, {0x1F7E0u, 0x1F7EBu}, {0x1F7F0u, 0x1F7F0u},
    {0x1F800u, 0x1F80Bu}, {0x1F810u, 0x1F847u}, {0x1F850u, 0x1F859u}, {0x1F860u, 0x1F887u},
    {0x1F890u, 0x1F8ADu}, {0x1F8B0u, 0x1F8BBu}, {0x1F8C0u, 0x1F8C1u}, {0x1F900u, 0x1FA53u},
    {0x1FA60u, 0x1FA6Du}, {0x1FA70u, 0x1FA7Cu}, {0x1FA80u, 0x1FA89u}, {0x1FA8Fu, 0x1FAC6u},
    {0x1FACEu, 0x1FADCu}, {0x1FADFu, 0x1FAE9u}, {0x1FAF0u, 0x1FAF8u}, {0x1FB00u, 0x1FB92u},
    {0x1FB94u, 0x1FBEFu},
};

template <size_t N>
bool in_ranges(const CodepointRange (&ranges)[N], uint32_t cp) noexcept {
    size_t lo = 0;
    size_t hi = N;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (ranges[mid].hi < cp) {
            lo = mid + 1;
        } else if (ranges[mid].lo > cp) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

constexpr std::array<uint8_t, 256> make_byte_class_table() noexcept {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 128; ++i) {
        if (i == '\r' || i == '\n') {
            t[static_cast<size_t>(i)] = CC_RN;
        } else if (i == '\t' || i == '\v' || i == '\f' || i == ' ') {
            t[static_cast<size_t>(i)] = CC_WS;
        } else if (i >= '0' && i <= '9') {
            t[static_cast<size_t>(i)] = CC_N;
        } else if ((i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z')) {
            t[static_cast<size_t>(i)] = CC_LM;
        } else {
            t[static_cast<size_t>(i)] = CC_OTHER;
        }
    }
    for (int i = 128; i < 256; ++i) {
        t[static_cast<size_t>(i)] = 5u;  // CC_NON_ASCII sentinel
    }
    return t;
}

static constexpr uint8_t CC_NON_ASCII = 5u;
static constexpr std::array<uint8_t, 256> kByteClass = make_byte_class_table();

inline bool is_unicode_ws_non_ascii(uint32_t cp) noexcept {
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u) return true;
    if (cp >= 0x2000u && cp <= 0x200Au) return true;
    return cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline CharClass classify_codepoint(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return static_cast<CharClass>(kByteClass[cp]);
    }
    // Fast-path exact Unicode 16.0.0 CJK / Hangul / Kana contiguous letter ranges
    // (disjoint from whitespace and \p{N}), avoiding 10-step binary search on CJK prose.
    if ((cp >= 0x4E00u && cp <= 0xA48Cu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x30A1u && cp <= 0x30FAu)) {
        return CC_LM;
    }
    if (is_unicode_ws_non_ascii(cp)) {
        return CC_WS;
    }
    if (in_ranges(kUnicodeLmRanges, cp)) {
        return CC_LM;
    }
    if (in_ranges(kUnicodeNRanges, cp)) {
        return CC_N;
    }
    return CC_OTHER;
}

struct DecodedCp {
    uint32_t cp;
    size_t next;
    CharClass cc;
};

// Decode one UTF-8 scalar value at text[pos]. Invalid byte sequences yield U+FFFD (1 byte consumed).
inline DecodedCp decode_utf8_at(std::string_view text, size_t pos) noexcept {
    const auto b0 = static_cast<uint8_t>(text[pos]);
    if (b0 < 0x80u) {
        return {b0, pos + 1, static_cast<CharClass>(kByteClass[b0])};
    }
    const size_t n = text.size();
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t(b0 & 0x1Fu)) << 6) | uint32_t(b1 & 0x3Fu);
            return {cp, pos + 2, classify_codepoint(cp)};
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12) |
                                (uint32_t(b1 & 0x3Fu) << 6) |
                                uint32_t(b2 & 0x3Fu);
            return {cp, pos + 3, classify_codepoint(cp)};
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const auto b3 = static_cast<uint8_t>(text[pos + 3]);
        const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x07u) << 18) |
                                (uint32_t(b1 & 0x3Fu) << 12) |
                                (uint32_t(b2 & 0x3Fu) << 6) |
                                uint32_t(b3 & 0x3Fu);
            return {cp, pos + 4, classify_codepoint(cp)};
        }
    }
    return {0xFFFDu, pos + 1, CC_OTHER};
}

inline unsigned char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<unsigned char>(c - 'A' + 'a');
    return static_cast<unsigned char>(c);
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.append("\xEF\xBF\xBD", 3);
    }
}

// ============================================================================
// Exact GPT-2 ByteLevel byte <-> unicode mapping table
// ============================================================================

struct ByteLevelTable {
    std::array<uint16_t, 256> byte_to_cp{};
    std::array<int16_t, 512> cp_to_byte{};

    constexpr ByteLevelTable() noexcept {
        cp_to_byte.fill(-1);
        std::array<bool, 256> present{};
        auto add = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t b = lo; b <= hi; ++b) {
                present[b] = true;
                byte_to_cp[b] = static_cast<uint16_t>(b);
                cp_to_byte[b] = static_cast<int16_t>(b);
            }
        };
        add(0x21u, 0x7Eu);  // '!' .. '~'
        add(0xA1u, 0xACu);  // '¡' .. '¬'
        add(0xAEu, 0xFFu);  // '®' .. 'ÿ'
        uint32_t next_cp = 256u;
        for (uint32_t b = 0; b < 256u; ++b) {
            if (!present[b]) {
                byte_to_cp[b] = static_cast<uint16_t>(next_cp);
                cp_to_byte[next_cp] = static_cast<int16_t>(b);
                ++next_cp;
            }
        }
    }
};

static constexpr ByteLevelTable kByteLevel{};

// ByteLevel uses printable ASCII and a subset of two-byte UTF-8 only.
inline bool append_byte_level(std::string_view text, std::string& arena) {
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<uint8_t>(text[i]);
        if (c >= 0x21 && c <= 0x7e) {
            arena.push_back(text[i]);
            continue;
        }
        if (c < 0xc2 || c > 0xc7 || i + 1 == text.size()) return false;
        const auto tail = static_cast<uint8_t>(text[++i]);
        if ((tail & 0xc0) != 0x80) return false;
        const int16_t b = kByteLevel.cp_to_byte[((c & 7) << 6) | (tail & 63)];
        if (b < 0) return false;
        arena.push_back(static_cast<char>(b));
    }
    return true;
}

// The previous end is the start of A. Adjacent A and B also give a view
// of the merged token, with no concatenation or per-string allocations.
struct RawMergeEntry {
    size_t split;
    size_t end;
};

// ============================================================================
// Exact Qwen4 regex pre-tokenizer (zero heap allocations per match)
// ============================================================================

template <typename EmitFn>
void pretokenize_callback(std::string_view text, EmitFn&& emit) {
    const char* data = text.data();
    const size_t n = text.size();

    auto scan_lm = [data, n, text](size_t end) noexcept -> size_t {
        while (end < n) {
            const uint8_t b = static_cast<uint8_t>(data[end]);
            const uint8_t c = kByteClass[b];
            if (c == CC_LM) {
                ++end;
                continue;
            }
            if (c != CC_NON_ASCII) break;
            // Fast-path 3-byte CJK Unified Ideographs (U+4E00..U+9FFF, all CC_LM).
            if (b >= 0xE4u && b <= 0xE9u && end + 2 < n) {
                const uint8_t b1 = static_cast<uint8_t>(data[end + 1]);
                const uint8_t b2 = static_cast<uint8_t>(data[end + 2]);
                if ((b > 0xE4u ? ((b1 & 0xC0u) == 0x80u) : (b1 >= 0xB8u && b1 <= 0xBFu)) &&
                    (b2 & 0xC0u) == 0x80u) {
                    end += 3;
                    continue;
                }
            }
            const auto d = decode_utf8_at(text, end);
            if (d.cc != CC_LM) break;
            end = d.next;
        }
        return end;
    };

    auto scan_other_rn = [data, n, text](size_t end) noexcept -> size_t {
        while (end < n) {
            const uint8_t b = static_cast<uint8_t>(data[end]);
            const uint8_t c = kByteClass[b];
            if (c == CC_OTHER) {
                ++end;
                continue;
            }
            if (c != CC_NON_ASCII) break;
            const auto d = decode_utf8_at(text, end);
            if (d.cc != CC_OTHER) break;
            end = d.next;
        }
        while (end < n && (data[end] == '\r' || data[end] == '\n')) ++end;
        return end;
    };

    size_t pos = 0;
    while (pos < n) {
        const auto b0 = static_cast<uint8_t>(data[pos]);
        const uint8_t cc0 = kByteClass[b0];

        // Ultra-fast ASCII hot paths (cover ~99% of English/code/JSON tokens).
        if (cc0 != CC_NON_ASCII) {
            if (cc0 == CC_LM) {
                const size_t end = scan_lm(pos + 1);
                emit(std::string_view(data + pos, end - pos));
                pos = end;
                continue;
            }
            if (cc0 == CC_N) {
                emit(std::string_view(data + pos, 1));
                ++pos;
                continue;
            }
            if (cc0 == CC_OTHER) {
                // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
                if (b0 == '\'' && pos + 1 < n) {
                    const unsigned char c1 = ascii_lower(data[pos + 1]);
                    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                        emit(std::string_view(data + pos, 2));
                        pos += 2;
                        continue;
                    }
                    if (pos + 2 < n) {
                        const unsigned char c2 = ascii_lower(data[pos + 2]);
                        if ((c1 == 'r' && c2 == 'e') ||
                            (c1 == 'v' && c2 == 'e') ||
                            (c1 == 'l' && c2 == 'l')) {
                            emit(std::string_view(data + pos, 3));
                            pos += 3;
                            continue;
                        }
                    }
                }
                if (pos + 1 < n) {
                    const uint8_t c1 = kByteClass[static_cast<uint8_t>(data[pos + 1])];
                    if (c1 == CC_LM) {
                        const size_t end = scan_lm(pos + 2);
                        emit(std::string_view(data + pos, end - pos));
                        pos = end;
                        continue;
                    }
                    if (c1 == CC_OTHER) {
                        const size_t end = scan_other_rn(pos + 2);
                        emit(std::string_view(data + pos, end - pos));
                        pos = end;
                        continue;
                    }
                    if (c1 == CC_RN) {
                        size_t end = pos + 2;
                        while (end < n && (data[end] == '\r' || data[end] == '\n')) ++end;
                        emit(std::string_view(data + pos, end - pos));
                        pos = end;
                        continue;
                    }
                    if (c1 != CC_NON_ASCII) {
                        emit(std::string_view(data + pos, 1));
                        ++pos;
                        continue;
                    }
                } else {
                    emit(std::string_view(data + pos, 1));
                    ++pos;
                    continue;
                }
            } else if (cc0 == CC_WS) {
                if (pos + 1 < n) {
                    const uint8_t c1 = kByteClass[static_cast<uint8_t>(data[pos + 1])];
                    if (c1 == CC_LM) {
                        const size_t end = scan_lm(pos + 2);
                        emit(std::string_view(data + pos, end - pos));
                        pos = end;
                        continue;
                    }
                    if (b0 == ' ' && c1 == CC_OTHER) {
                        const size_t end = scan_other_rn(pos + 2);
                        emit(std::string_view(data + pos, end - pos));
                        pos = end;
                        continue;
                    }
                    if (c1 == CC_N || (b0 != ' ' && c1 == CC_OTHER)) {
                        emit(std::string_view(data + pos, 1));
                        ++pos;
                        continue;
                    }
                    if (c1 == CC_WS || c1 == CC_RN) {
                        size_t cur = pos + 2;
                        size_t prev_start = pos + 1;
                        size_t last_rn_end = (c1 == CC_RN) ? (pos + 2) : 0;
                        bool saw_rn = (c1 == CC_RN);
                        while (cur < n) {
                            const uint8_t b = static_cast<uint8_t>(data[cur]);
                            const uint8_t cc = kByteClass[b];
                            if (cc == CC_WS) {
                                prev_start = cur;
                                ++cur;
                            } else if (cc == CC_RN) {
                                prev_start = cur;
                                ++cur;
                                saw_rn = true;
                                last_rn_end = cur;
                            } else if (cc == CC_NON_ASCII) {
                                const auto d = decode_utf8_at(text, cur);
                                if (d.cc != CC_WS && d.cc != CC_RN) break;
                                prev_start = cur;
                                cur = d.next;
                                if (d.cc == CC_RN) {
                                    saw_rn = true;
                                    last_rn_end = cur;
                                }
                            } else {
                                break;
                            }
                        }
                        if (saw_rn) {
                            emit(std::string_view(data + pos, last_rn_end - pos));
                            pos = last_rn_end;
                            continue;
                        }
                        if (cur == n) {
                            emit(std::string_view(data + pos, cur - pos));
                            pos = cur;
                            continue;
                        }
                        emit(std::string_view(data + pos, prev_start - pos));
                        pos = prev_start;
                        continue;
                    }
                } else {
                    emit(std::string_view(data + pos, 1));
                    ++pos;
                    continue;
                }
            } else {
                // cc0 == CC_RN: Alt 5 (\s*[\r\n]+)
                size_t cur = pos + 1;
                size_t last_rn_end = pos + 1;
                while (cur < n) {
                    const uint8_t b = static_cast<uint8_t>(data[cur]);
                    const uint8_t cc = kByteClass[b];
                    if (cc == CC_RN) {
                        ++cur;
                        last_rn_end = cur;
                    } else if (cc == CC_WS) {
                        ++cur;
                    } else if (cc == CC_NON_ASCII) {
                        const auto d = decode_utf8_at(text, cur);
                        if (d.cc != CC_WS && d.cc != CC_RN) break;
                        cur = d.next;
                        if (d.cc == CC_RN) last_rn_end = cur;
                    } else {
                        break;
                    }
                }
                emit(std::string_view(data + pos, last_rn_end - pos));
                pos = last_rn_end;
                continue;
            }
        }

        const auto d0 = decode_utf8_at(text, pos);

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (d0.cc == CC_LM) {
            const size_t end = scan_lm(d0.next);
            emit(std::string_view(data + pos, end - pos));
            pos = end;
            continue;
        }
        if (d0.cc != CC_RN && d0.cc != CC_N && d0.next < n) {
            const auto d1 = decode_utf8_at(text, d0.next);
            if (d1.cc == CC_LM) {
                const size_t end = scan_lm(d1.next);
                emit(std::string_view(data + pos, end - pos));
                pos = end;
                continue;
            }
        }

        // Alt 3: \p{N}
        if (d0.cc == CC_N) {
            emit(std::string_view(data + pos, d0.next - pos));
            pos = d0.next;
            continue;
        }

        // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            bool matched = false;
            size_t sym_end = 0;
            if (data[pos] == ' ' && pos + 1 < n) {
                const auto d1 = decode_utf8_at(text, pos + 1);
                if (d1.cc == CC_OTHER) {
                    matched = true;
                    sym_end = d1.next;
                }
            } else if (d0.cc == CC_OTHER) {
                matched = true;
                sym_end = d0.next;
            }
            if (matched) {
                const size_t end = scan_other_rn(sym_end);
                emit(std::string_view(data + pos, end - pos));
                pos = end;
                continue;
            }
        }

        // Alt 5: \s*[\r\n]+
        // Alt 6: \s+(?!\S)
        // Alt 7: \s+
        if (d0.cc == CC_WS || d0.cc == CC_RN) {
            size_t cur = d0.next;
            size_t prev_start = pos;
            size_t last_rn_end = (d0.cc == CC_RN) ? d0.next : 0;
            bool saw_rn = (d0.cc == CC_RN);
            while (cur < n) {
                const uint8_t b = static_cast<uint8_t>(data[cur]);
                const uint8_t cc = kByteClass[b];
                if (cc == CC_WS || cc == CC_RN) {
                    prev_start = cur;
                    ++cur;
                    if (cc == CC_RN) {
                        saw_rn = true;
                        last_rn_end = cur;
                    }
                } else if (cc == CC_NON_ASCII) {
                    const auto d = decode_utf8_at(text, cur);
                    if (d.cc != CC_WS && d.cc != CC_RN) break;
                    prev_start = cur;
                    cur = d.next;
                    if (d.cc == CC_RN) {
                        saw_rn = true;
                        last_rn_end = cur;
                    }
                } else {
                    break;
                }
            }
            if (saw_rn) {
                emit(std::string_view(data + pos, last_rn_end - pos));
                pos = last_rn_end;
                continue;
            }
            if (cur == n) {
                emit(std::string_view(data + pos, cur - pos));
                pos = cur;
                continue;
            }
            if (prev_start > pos) {
                emit(std::string_view(data + pos, prev_start - pos));
                pos = prev_start;
                continue;
            }
            emit(std::string_view(data + pos, cur - pos));
            pos = cur;
            continue;
        }

        // Fallback (unreachable given CC partition, keeps loop strictly monotonic).
        emit(std::string_view(data + pos, d0.next - pos));
        pos = d0.next;
    }
}

// ============================================================================
// Exact O200k (GPT-4o / Muse Glimmer 1.5) regex pre-tokenizer
// Verified 0 mismatches across Unicode 16.0.0 against HF tokenizers 0.22.2:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|
//   \p{N}{1,3}|
//    ?[^\s\p{L}\p{N}]+[\r\n/]*|
//   \s*[\r\n]+|\s+(?!\S)|\s+
// ============================================================================

enum O200kClass : uint8_t {
    O2_OTHER = 0,  // [^\s\p{L}\p{M}\p{N}]
    O2_LU = 1,     // \p{Lu} | \p{Lt}
    O2_LL = 2,     // \p{Ll}
    O2_LO = 3,     // \p{Lm} | \p{Lo}
    O2_M = 4,      // \p{M}
    O2_N = 5,      // \p{N}
    O2_WS = 6,     // \s excluding \r and \n
    O2_RN = 7,     // \r or \n
};

static constexpr uint8_t O2_NON_ASCII = 8u;

constexpr std::array<uint8_t, 256> make_o200k_byte_class_table() noexcept {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 128; ++i) {
        if (i == '\r' || i == '\n') {
            t[static_cast<size_t>(i)] = O2_RN;
        } else if (i == '\t' || i == '\v' || i == '\f' || i == ' ') {
            t[static_cast<size_t>(i)] = O2_WS;
        } else if (i >= '0' && i <= '9') {
            t[static_cast<size_t>(i)] = O2_N;
        } else if (i >= 'A' && i <= 'Z') {
            t[static_cast<size_t>(i)] = O2_LU;
        } else if (i >= 'a' && i <= 'z') {
            t[static_cast<size_t>(i)] = O2_LL;
        } else {
            t[static_cast<size_t>(i)] = O2_OTHER;
        }
    }
    for (int i = 128; i < 256; ++i) {
        t[static_cast<size_t>(i)] = O2_NON_ASCII;
    }
    return t;
}

static constexpr std::array<uint8_t, 256> kO200kByteClass = make_o200k_byte_class_table();

inline O200kClass classify_o200k_codepoint(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return static_cast<O200kClass>(kO200kByteClass[cp]);
    }
    // Fast-path CJK / Hangul / Kana contiguous Lm|Lo ranges (verified 100% Lm|Lo in Unicode 16.0.0).
    if ((cp >= 0x4E00u && cp <= 0xA48Cu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x30A1u && cp <= 0x30FAu)) {
        return O2_LO;
    }
    if (is_unicode_ws_non_ascii(cp)) {
        return O2_WS;
    }
    if (in_ranges(kUnicodeLmRanges, cp)) {
        if (in_ranges(kUnicodeLuLtRanges, cp)) return O2_LU;
        if (in_ranges(kUnicodeLlRanges, cp)) return O2_LL;
        if (in_ranges(kUnicodeMRanges, cp)) return O2_M;
        return O2_LO;
    }
    if (in_ranges(kUnicodeNRanges, cp)) {
        return O2_N;
    }
    return O2_OTHER;
}

struct DecodedO200kCp {
    uint32_t cp;
    size_t next;
    O200kClass oc;
};

inline DecodedO200kCp decode_o200k_at(std::string_view text, size_t pos) noexcept {
    const auto b0 = static_cast<uint8_t>(text[pos]);
    if (b0 < 0x80u) {
        return {b0, pos + 1, static_cast<O200kClass>(kO200kByteClass[b0])};
    }
    const size_t n = text.size();
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t(b0 & 0x1Fu)) << 6) | uint32_t(b1 & 0x3Fu);
            return {cp, pos + 2, classify_o200k_codepoint(cp)};
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12) |
                                (uint32_t(b1 & 0x3Fu) << 6) |
                                uint32_t(b2 & 0x3Fu);
            return {cp, pos + 3, classify_o200k_codepoint(cp)};
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const auto b3 = static_cast<uint8_t>(text[pos + 3]);
        const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x07u) << 18) |
                                (uint32_t(b1 & 0x3Fu) << 12) |
                                (uint32_t(b2 & 0x3Fu) << 6) |
                                uint32_t(b3 & 0x3Fu);
            return {cp, pos + 4, classify_o200k_codepoint(cp)};
        }
    }
    return {0xFFFDu, pos + 1, O2_OTHER};
}

inline bool is_o2_prefix(O200kClass oc) noexcept {
    // [^\r\n\p{L}\p{N}]
    return oc == O2_OTHER || oc == O2_WS || oc == O2_M;
}

inline bool is_o2_a(O200kClass oc) noexcept {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return oc == O2_LU || oc == O2_LO || oc == O2_M;
}

inline bool is_o2_b(O200kClass oc) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return oc == O2_LL || oc == O2_LO || oc == O2_M;
}

inline bool is_o2_shared(O200kClass oc) noexcept {
    // A \cap B = [\p{Lm}\p{Lo}\p{M}]
    return oc == O2_LO || oc == O2_M;
}

inline bool is_o2_sym(O200kClass oc) noexcept {
    // [^\s\p{L}\p{N}]
    return oc == O2_OTHER || oc == O2_M;
}

inline size_t match_o200k_contraction(const char* data, size_t n, size_t pos) noexcept {
    if (pos + 1 < n && data[pos] == '\'') {
        const unsigned char c1 = ascii_lower(data[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return pos + 2;
        }
        if (pos + 2 < n) {
            const unsigned char c2 = ascii_lower(data[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
    }
    return pos;
}

template <typename EmitFn>
void pretokenize_o200k_callback(std::string_view text, EmitFn&& emit) {
    const char* data = text.data();
    const size_t n = text.size();

    auto match_a_star_b_plus = [text, n](size_t start) noexcept -> size_t {
        size_t q = start;
        size_t last_s_end = 0;
        while (q < n) {
            const auto d = decode_o200k_at(text, q);
            if (!is_o2_a(d.oc)) break;
            q = d.next;
            if (is_o2_shared(d.oc)) last_s_end = q;
        }
        if (q < n) {
            const auto dq = decode_o200k_at(text, q);
            if (is_o2_b(dq.oc)) {
                size_t end = dq.next;
                while (end < n) {
                    const auto de = decode_o200k_at(text, end);
                    if (!is_o2_b(de.oc)) break;
                    end = de.next;
                }
                return end;
            }
        }
        return last_s_end;
    };

    auto match_a_plus_b_star = [text, n](size_t start) noexcept -> size_t {
        if (start >= n) return 0;
        const auto d0 = decode_o200k_at(text, start);
        if (!is_o2_a(d0.oc)) return 0;
        size_t q = d0.next;
        while (q < n) {
            const auto d = decode_o200k_at(text, q);
            if (!is_o2_a(d.oc)) break;
            q = d.next;
        }
        while (q < n) {
            const auto d = decode_o200k_at(text, q);
            if (!is_o2_b(d.oc)) break;
            q = d.next;
        }
        return q;
    };

    size_t pos = 0;
    while (pos < n) {
        const auto d0 = decode_o200k_at(text, pos);

        // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        {
            size_t end = 0;
            if (is_o2_prefix(d0.oc)) {
                if (d0.next < n) {
                    end = match_a_star_b_plus(d0.next);
                }
                if (end == 0 && d0.oc == O2_M) {
                    end = match_a_star_b_plus(pos);
                }
            } else {
                end = match_a_star_b_plus(pos);
            }
            if (end > 0) {
                end = match_o200k_contraction(data, n, end);
                emit(std::string_view(data + pos, end - pos));
                pos = end;
                continue;
            }
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        {
            size_t end = 0;
            if (is_o2_prefix(d0.oc)) {
                if (d0.next < n) {
                    end = match_a_plus_b_star(d0.next);
                }
                if (end == 0 && d0.oc == O2_M) {
                    end = match_a_plus_b_star(pos);
                }
            } else {
                end = match_a_plus_b_star(pos);
            }
            if (end > 0) {
                end = match_o200k_contraction(data, n, end);
                emit(std::string_view(data + pos, end - pos));
                pos = end;
                continue;
            }
        }

        // Alt 3: \p{N}{1,3}
        if (d0.oc == O2_N) {
            size_t end = d0.next;
            for (int k = 1; k < 3 && end < n; ++k) {
                const auto dk = decode_o200k_at(text, end);
                if (dk.oc != O2_N) break;
                end = dk.next;
            }
            emit(std::string_view(data + pos, end - pos));
            pos = end;
            continue;
        }

        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t sym_end = 0;
            if (data[pos] == ' ' && pos + 1 < n) {
                const auto d1 = decode_o200k_at(text, pos + 1);
                if (is_o2_sym(d1.oc)) {
                    sym_end = d1.next;
                }
            } else if (is_o2_sym(d0.oc)) {
                sym_end = d0.next;
            }
            if (sym_end > 0) {
                while (sym_end < n) {
                    const auto ds = decode_o200k_at(text, sym_end);
                    if (!is_o2_sym(ds.oc)) break;
                    sym_end = ds.next;
                }
                while (sym_end < n &&
                       (data[sym_end] == '\r' || data[sym_end] == '\n' || data[sym_end] == '/')) {
                    ++sym_end;
                }
                emit(std::string_view(data + pos, sym_end - pos));
                pos = sym_end;
                continue;
            }
        }

        // Alt 5: \s*[\r\n]+
        // Alt 6: \s+(?!\S)
        // Alt 7: \s+
        if (d0.oc == O2_WS || d0.oc == O2_RN) {
            size_t cur = d0.next;
            size_t prev_start = pos;
            size_t last_rn_end = (d0.oc == O2_RN) ? d0.next : 0;
            bool saw_rn = (d0.oc == O2_RN);
            while (cur < n) {
                const auto d = decode_o200k_at(text, cur);
                if (d.oc != O2_WS && d.oc != O2_RN) break;
                prev_start = cur;
                cur = d.next;
                if (d.oc == O2_RN) {
                    saw_rn = true;
                    last_rn_end = cur;
                }
            }
            if (saw_rn) {
                emit(std::string_view(data + pos, last_rn_end - pos));
                pos = last_rn_end;
                continue;
            }
            if (cur == n) {
                emit(std::string_view(data + pos, cur - pos));
                pos = cur;
                continue;
            }
            if (prev_start > pos) {
                emit(std::string_view(data + pos, prev_start - pos));
                pos = prev_start;
                continue;
            }
            emit(std::string_view(data + pos, cur - pos));
            pos = cur;
            continue;
        }

        // Fallback (unreachable given O200kClass partition, keeps loop strictly monotonic).
        emit(std::string_view(data + pos, d0.next - pos));
        pos = d0.next;
    }
}

// ============================================================================
// Hy4.1 three-stage Split(Isolated) pre-tokenizer (zero heap allocations):
//   Stage 1: \p{N}{1,3}
//   Stage 2: [\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+
//   Stage 3: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//          | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//          |  ?[\p{P}\p{S}]+[\r\n]*
//          | \s*[\r\n]+ | \s+(?!\S) | \s+
// ============================================================================

enum Hy41Class : uint8_t {
    HY_OTHER = 0,  // Control/format/unassigned/etc.
    HY_L = 1,      // \p{L}
    HY_M = 2,      // \p{M}
    HY_N = 3,      // \p{N}
    HY_PS = 4,     // \p{P} | \p{S}
    HY_WS = 5,     // \s excluding \r and \n
    HY_RN = 6,     // \r or \n
};

static constexpr uint8_t HY_NON_ASCII = 7u;

constexpr std::array<uint8_t, 256> make_hy41_byte_class_table() noexcept {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 128; ++i) {
        if (i == '\r' || i == '\n') {
            t[static_cast<size_t>(i)] = HY_RN;
        } else if (i == '\t' || i == '\v' || i == '\f' || i == ' ') {
            t[static_cast<size_t>(i)] = HY_WS;
        } else if (i >= '0' && i <= '9') {
            t[static_cast<size_t>(i)] = HY_N;
        } else if ((i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z')) {
            t[static_cast<size_t>(i)] = HY_L;
        } else if ((i >= 0x21 && i <= 0x2F) || (i >= 0x3A && i <= 0x40) ||
                   (i >= 0x5B && i <= 0x60) || (i >= 0x7B && i <= 0x7E)) {
            t[static_cast<size_t>(i)] = HY_PS;
        } else {
            t[static_cast<size_t>(i)] = HY_OTHER;
        }
    }
    for (int i = 128; i < 256; ++i) {
        t[static_cast<size_t>(i)] = HY_NON_ASCII;
    }
    return t;
}

static constexpr std::array<uint8_t, 256> kHy41ByteClass = make_hy41_byte_class_table();

inline Hy41Class classify_hy41_codepoint(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return static_cast<Hy41Class>(kHy41ByteClass[cp]);
    }
    // Fast path for contiguous CJK / Hangul / Kana letter blocks (all \p{L}).
    if ((cp >= 0x4E00u && cp <= 0xA48Cu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x30A1u && cp <= 0x30FAu)) {
        return HY_L;
    }
    if (is_unicode_ws_non_ascii(cp)) {
        return HY_WS;
    }
    if (in_ranges(kUnicodeLmRanges, cp)) {
        return in_ranges(kUnicodeMRanges, cp) ? HY_M : HY_L;
    }
    if (in_ranges(kUnicodePsRanges, cp)) {
        return HY_PS;
    }
    if (in_ranges(kUnicodeNRanges, cp)) {
        return HY_N;
    }
    return HY_OTHER;
}

struct DecodedHy41Cp {
    uint32_t cp;
    size_t next;
    Hy41Class hc;
};

inline DecodedHy41Cp decode_hy41_at(std::string_view text, size_t pos) noexcept {
    const auto b0 = static_cast<uint8_t>(text[pos]);
    if (b0 < 0x80u) {
        return {b0, pos + 1, static_cast<Hy41Class>(kHy41ByteClass[b0])};
    }
    const size_t n = text.size();
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x1Fu) << 6) | uint32_t(b1 & 0x3Fu);
            return {cp, pos + 2, classify_hy41_codepoint(cp)};
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x0Fu) << 12) |
                                (uint32_t(b1 & 0x3Fu) << 6) |
                                uint32_t(b2 & 0x3Fu);
            return {cp, pos + 3, classify_hy41_codepoint(cp)};
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < n) {
        const auto b1 = static_cast<uint8_t>(text[pos + 1]);
        const auto b2 = static_cast<uint8_t>(text[pos + 2]);
        const auto b3 = static_cast<uint8_t>(text[pos + 3]);
        const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                         : ((b1 & 0xC0u) == 0x80u);
        if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (uint32_t(b0 & 0x07u) << 18) |
                                (uint32_t(b1 & 0x3Fu) << 12) |
                                (uint32_t(b2 & 0x3Fu) << 6) |
                                uint32_t(b3 & 0x3Fu);
            return {cp, pos + 4, classify_hy41_codepoint(cp)};
        }
    }
    return {0xFFFDu, pos + 1, HY_OTHER};
}

inline bool is_hy41_cjk_kana(uint32_t cp) noexcept {
    // Matches [\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF].
    return (cp >= 0x4E00u && cp <= 0x9FA5u) ||
           (cp >= 0x3040u && cp <= 0x30FFu);
}

template <typename EmitFn>
void pretokenize_hy41_stage3(std::string_view piece, EmitFn&& emit) {
    const char* data = piece.data();
    const size_t n = piece.size();

    auto scan_lm = [data, n, piece](size_t end) noexcept -> size_t {
        while (end < n) {
            const auto b = static_cast<uint8_t>(data[end]);
            const uint8_t c = kHy41ByteClass[b];
            if (c == HY_L) {
                ++end;
                continue;
            }
            if (c != HY_NON_ASCII) break;
            const auto d = decode_hy41_at(piece, end);
            if (d.hc != HY_L && d.hc != HY_M) break;
            end = d.next;
        }
        return end;
    };

    auto scan_ps_rn = [data, n, piece](size_t end) noexcept -> size_t {
        while (end < n) {
            const auto b = static_cast<uint8_t>(data[end]);
            const uint8_t c = kHy41ByteClass[b];
            if (c == HY_PS) {
                ++end;
                continue;
            }
            if (c != HY_NON_ASCII) break;
            const auto d = decode_hy41_at(piece, end);
            if (d.hc != HY_PS) break;
            end = d.next;
        }
        while (end < n && (data[end] == '\r' || data[end] == '\n')) ++end;
        return end;
    };

    size_t gap_start = 0;
    size_t pos = 0;
    while (pos < n) {
        const auto d0 = decode_hy41_at(piece, pos);
        size_t match_end = 0;

        // Alt 1: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        if (d0.cp < 0x80u && d0.hc == HY_PS && pos + 1 < n &&
            kHy41ByteClass[static_cast<uint8_t>(data[pos + 1])] == HY_L) {
            size_t end = pos + 2;
            while (end < n && kHy41ByteClass[static_cast<uint8_t>(data[end])] == HY_L) {
                ++end;
            }
            match_end = end;
        }
        // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        else if (d0.hc == HY_L || d0.hc == HY_M) {
            match_end = scan_lm(d0.next);
        } else if (d0.hc != HY_RN && d0.hc != HY_PS && d0.next < n) {
            const auto d1 = decode_hy41_at(piece, d0.next);
            if (d1.hc == HY_L || d1.hc == HY_M) {
                match_end = scan_lm(d1.next);
            }
        }

        // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
        if (match_end == 0) {
            if (d0.cp == ' ' && pos + 1 < n) {
                const auto d1 = decode_hy41_at(piece, pos + 1);
                if (d1.hc == HY_PS) {
                    match_end = scan_ps_rn(d1.next);
                }
            } else if (d0.hc == HY_PS) {
                match_end = scan_ps_rn(d0.next);
            }
        }

        // Alt 4: \s*[\r\n]+
        // Alt 5: \s+(?!\S)
        // Alt 6: \s+
        if (match_end == 0 && (d0.hc == HY_WS || d0.hc == HY_RN)) {
            size_t cur = d0.next;
            size_t prev_start = pos;
            size_t last_rn_end = (d0.hc == HY_RN) ? d0.next : 0;
            bool saw_rn = (d0.hc == HY_RN);
            while (cur < n) {
                const auto b = static_cast<uint8_t>(data[cur]);
                const uint8_t c = kHy41ByteClass[b];
                if (c == HY_WS || c == HY_RN) {
                    prev_start = cur;
                    ++cur;
                    if (c == HY_RN) {
                        saw_rn = true;
                        last_rn_end = cur;
                    }
                } else if (c == HY_NON_ASCII) {
                    const auto d = decode_hy41_at(piece, cur);
                    if (d.hc != HY_WS && d.hc != HY_RN) break;
                    prev_start = cur;
                    cur = d.next;
                    if (d.hc == HY_RN) {
                        saw_rn = true;
                        last_rn_end = cur;
                    }
                } else {
                    break;
                }
            }
            if (saw_rn) {
                match_end = last_rn_end;
            } else if (cur == n) {
                match_end = cur;
            } else if (prev_start > pos) {
                match_end = prev_start;
            } else {
                match_end = cur;
            }
        }

        if (match_end > 0) {
            if (pos > gap_start) {
                emit(std::string_view(data + gap_start, pos - gap_start));
            }
            emit(std::string_view(data + pos, match_end - pos));
            pos = match_end;
            gap_start = match_end;
        } else {
            // Unmatched codepoint stays merged in the gap between Isolated matches.
            pos = d0.next;
        }
    }

    if (gap_start < n) {
        emit(std::string_view(data + gap_start, n - gap_start));
    }
}

template <typename EmitFn>
void pretokenize_hy41_stage2(std::string_view piece, EmitFn&& emit) {
    const char* data = piece.data();
    const size_t n = piece.size();
    size_t gap_start = 0;
    size_t pos = 0;

    while (pos < n) {
        const auto b0 = static_cast<uint8_t>(data[pos]);
        if (b0 < 0x80u) {
            ++pos;
            continue;
        }
        const auto d0 = decode_hy41_at(piece, pos);
        if (!is_hy41_cjk_kana(d0.cp)) {
            pos = d0.next;
            continue;
        }
        const size_t run_start = pos;
        size_t run_end = d0.next;
        while (run_end < n) {
            const auto b = static_cast<uint8_t>(data[run_end]);
            if (b < 0x80u) break;
            const auto dk = decode_hy41_at(piece, run_end);
            if (!is_hy41_cjk_kana(dk.cp)) break;
            run_end = dk.next;
        }
        if (run_start > gap_start) {
            pretokenize_hy41_stage3(std::string_view(data + gap_start, run_start - gap_start), emit);
        }
        pretokenize_hy41_stage3(std::string_view(data + run_start, run_end - run_start), emit);
        pos = run_end;
        gap_start = run_end;
    }

    if (gap_start < n) {
        pretokenize_hy41_stage3(std::string_view(data + gap_start, n - gap_start), emit);
    }
}

template <typename EmitFn>
void pretokenize_hy41_callback(std::string_view text, EmitFn&& emit) {
    const char* data = text.data();
    const size_t n = text.size();
    size_t gap_start = 0;
    size_t pos = 0;

    while (pos < n) {
        const auto b0 = static_cast<uint8_t>(data[pos]);
        bool is_num = false;
        size_t next_pos = pos + 1;
        if (b0 < 0x80u) {
            is_num = (b0 >= '0' && b0 <= '9');
        } else {
            const auto d0 = decode_hy41_at(text, pos);
            is_num = (d0.hc == HY_N);
            next_pos = d0.next;
        }

        if (!is_num) {
            pos = next_pos;
            continue;
        }

        if (pos > gap_start) {
            pretokenize_hy41_stage2(std::string_view(data + gap_start, pos - gap_start), emit);
        }

        // Stage 1: \p{N}{1,3}. A number chunk never matches Stage 2 or Stage 3, so emit directly.
        size_t end = next_pos;
        for (int k = 1; k < 3 && end < n; ++k) {
            const auto b = static_cast<uint8_t>(data[end]);
            if (b < 0x80u) {
                if (b < '0' || b > '9') break;
                ++end;
            } else {
                const auto dk = decode_hy41_at(text, end);
                if (dk.hc != HY_N) break;
                end = dk.next;
            }
        }
        emit(std::string_view(data + pos, end - pos));
        pos = end;
        gap_start = end;
    }

    if (gap_start < n) {
        pretokenize_hy41_stage2(std::string_view(data + gap_start, n - gap_start), emit);
    }
}

// ============================================================================
// Compact open-addressing hash tables (zero per-entry heap allocations)
// ============================================================================

inline uint64_t hash_bytes(std::string_view sv) noexcept {
    // Fast branchless-tail 64-bit hash (zero variable-length memcpy calls).
    const char* p = sv.data();
    size_t len = sv.size();
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (len <= 8) {
        uint64_t v = 0;
        if (len >= 4) {
            uint32_t lo = 0;
            uint32_t hi = 0;
            std::memcpy(&lo, p, 4);
            std::memcpy(&hi, p + len - 4, 4);
            v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        } else if (len > 0) {
            v = static_cast<uint64_t>(static_cast<uint8_t>(p[0])) |
                (static_cast<uint64_t>(static_cast<uint8_t>(p[len >> 1])) << 8) |
                (static_cast<uint64_t>(static_cast<uint8_t>(p[len - 1])) << 16);
        }
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        h *= 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 29);
    }
    while (len >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        h ^= w;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    if (len > 0) {
        uint64_t w = 0;
        std::memcpy(&w, p + len - 8, 8);
        h ^= w;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
    }
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 29);
}

inline bool eq_bytes_fast(const char* a, const char* b, size_t len) noexcept {
    if (len >= 8) {
        size_t i = 0;
        while (i + 8 <= len) {
            uint64_t wa = 0;
            uint64_t wb = 0;
            std::memcpy(&wa, a + i, 8);
            std::memcpy(&wb, b + i, 8);
            if (wa != wb) return false;
            i += 8;
        }
        if (i < len) {
            uint64_t wa = 0;
            uint64_t wb = 0;
            std::memcpy(&wa, a + len - 8, 8);
            std::memcpy(&wb, b + len - 8, 8);
            return wa == wb;
        }
        return true;
    }
    if (len >= 4) {
        uint32_t a0 = 0;
        uint32_t b0 = 0;
        uint32_t a1 = 0;
        uint32_t b1 = 0;
        std::memcpy(&a0, a, 4);
        std::memcpy(&b0, b, 4);
        std::memcpy(&a1, a + len - 4, 4);
        std::memcpy(&b1, b + len - 4, 4);
        return (a0 == b0) && (a1 == b1);
    }
    if (len == 3) {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    }
    if (len == 2) {
        return a[0] == b[0] && a[1] == b[1];
    }
    return len == 0 || a[0] == b[0];
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline size_t next_pow2(size_t x) noexcept {
    size_t p = 16;
    while (p < x) p <<= 1;
    return p;
}

struct MergeEntry {
    uint64_t pair_key = UINT64_MAX;  // (left_id << 32) | right_id; UINT64_MAX = empty
    int32_t merged_id = -1;
    uint32_t rank = UINT32_MAX;
};

struct AddedToken {
    std::string content;
    int64_t id = -1;
    bool special = false;
};

// ============================================================================
// Streaming RFC 8259 JSON parser tailored for HuggingFace tokenizer.json
// ============================================================================

class JsonReader {
public:
    explicit JsonReader(std::string_view src) : src_(src) {}

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
            // Pretty-printed HF files have long runs of indentation.
            while (src_.size() - pos_ >= 4 && std::memcmp(src_.data() + pos_, "    ", 4) == 0) {
                pos_ += 4;
            }
        }
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size()) {
            throw std::runtime_error("unexpected end of JSON at offset " + std::to_string(pos_));
        }
        return src_[pos_];
    }

    void expect(char expected) {
        const char c = peek();
        if (c != expected) {
            throw std::runtime_error(std::string("expected '") + expected + "' at offset " +
                                     std::to_string(pos_));
        }
        ++pos_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    std::string_view read_string_view(std::string& scratch) {
        expect('"');
        const size_t start = pos_;
        while (pos_ < src_.size()) {
            const auto c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return src_.substr(start, pos_ - start - 1);
            if (c == '\\' || c < 0x20) break;
        }
        // Delegate escapes and diagnostics to the general reader.
        pos_ = start - 1;
        read_string(scratch);
        return scratch;
    }

    void read_string(std::string& out) {
        expect('"');
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return;
            if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::runtime_error("unescaped control character in JSON string at offset " +
                                         std::to_string(pos_ - 1));
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= src_.size()) {
                throw std::runtime_error("unterminated escape in JSON string");
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                            throw std::runtime_error("missing low surrogate in JSON string at offset " +
                                                     std::to_string(pos_));
                        }
                        pos_ += 2;
                        const uint32_t low = read_hex4();
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            throw std::runtime_error("invalid low surrogate in JSON string");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        throw std::runtime_error("unexpected low surrogate in JSON string");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    throw std::runtime_error("invalid escape sequence in JSON string");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }

    int64_t read_int() {
        skip_ws();
        const size_t start = pos_;
        bool neg = false;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            throw std::runtime_error("expected integer in JSON at offset " + std::to_string(start));
        }
        constexpr uint64_t kMaxPos = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        const uint64_t limit = neg ? (kMaxPos + 1u) : kMaxPos;
        uint64_t val = 0;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            const uint64_t digit = static_cast<uint64_t>(src_[pos_++] - '0');
            if (val > (limit - digit) / 10u) {
                throw std::runtime_error("integer overflow in JSON at offset " + std::to_string(start));
            }
            val = val * 10u + digit;
        }
        if (neg) {
            if (val == kMaxPos + 1u) {
                return std::numeric_limits<int64_t>::min();
            }
            return -static_cast<int64_t>(val);
        }
        return static_cast<int64_t>(val);
    }

    bool read_bool() {
        skip_ws();
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return false;
        }
        throw std::runtime_error("expected boolean in JSON at offset " + std::to_string(pos_));
    }

    void skip_value() {
        const char c = peek();
        if (c == '"') {
            skip_string();
        } else if (c == '{') {
            ++pos_;
            if (consume('}')) return;
            for (;;) {
                skip_string();
                expect(':');
                skip_value();
                if (consume('}')) return;
                expect(',');
            }
        } else if (c == '[') {
            ++pos_;
            if (consume(']')) return;
            for (;;) {
                skip_value();
                if (consume(']')) return;
                expect(',');
            }
        } else if (c == 't') {
            expect_literal("true");
        } else if (c == 'f') {
            expect_literal("false");
        } else if (c == 'n') {
            expect_literal("null");
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            skip_number();
        } else {
            throw std::runtime_error("unexpected JSON token at offset " + std::to_string(pos_));
        }
    }

    void ensure_eof() {
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("trailing content in JSON at offset " + std::to_string(pos_));
        }
    }

private:
    uint32_t read_hex4() {
        if (pos_ + 4 > src_.size()) {
            throw std::runtime_error("truncated \\uXXXX escape in JSON string");
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                throw std::runtime_error("invalid hex digit in \\uXXXX escape");
            }
        }
        return val;
    }

    void skip_string() {
        expect('"');
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("unterminated JSON escape");
                const char esc = src_[pos_++];
                if (esc == 'u') {
                    if (pos_ + 4 > src_.size()) throw std::runtime_error("truncated \\u escape");
                    pos_ += 4;
                }
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }

    void skip_number() {
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            throw std::runtime_error("invalid JSON number");
        }
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("invalid JSON number fraction");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("invalid JSON number exponent");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
    }

    void expect_literal(std::string_view lit) {
        if (src_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("expected JSON literal " + std::string(lit));
        }
        pos_ += lit.size();
    }

    std::string_view src_;
    size_t pos_ = 0;
};

// Trim leading/trailing Unicode/ASCII whitespace (matching Jinja `| trim`).
std::string_view trim_ws(std::string_view sv) noexcept {
    size_t start = 0;
    while (start < sv.size()) {
        const auto d = decode_utf8_at(sv, start);
        if (d.cc != CC_WS && d.cc != CC_RN) break;
        start = d.next;
    }
    size_t end = sv.size();
    while (end > start) {
        // Walk backwards to UTF-8 lead byte.
        size_t p = end - 1;
        while (p > start && (static_cast<uint8_t>(sv[p]) & 0xC0u) == 0x80u) {
            --p;
        }
        const auto d = decode_utf8_at(sv, p);
        if (d.next != end || (d.cc != CC_WS && d.cc != CC_RN)) break;
        end = p;
    }
    return sv.substr(start, end - start);
}

// Returns true if buf consists strictly of complete valid UTF-8 scalar values.
inline bool is_complete_valid_utf8(std::string_view buf) noexcept {
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const auto b0 = static_cast<uint8_t>(buf[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 2 > n) return false;
            if ((static_cast<uint8_t>(buf[i + 1]) & 0xC0u) != 0x80u) return false;
            i += 2;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 3 > n) return false;
            const auto b1 = static_cast<uint8_t>(buf[i + 1]);
            const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                             : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok || (static_cast<uint8_t>(buf[i + 2]) & 0xC0u) != 0x80u) return false;
            i += 3;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 4 > n) return false;
            const auto b1 = static_cast<uint8_t>(buf[i + 1]);
            const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                             : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok ||
                (static_cast<uint8_t>(buf[i + 2]) & 0xC0u) != 0x80u ||
                (static_cast<uint8_t>(buf[i + 3]) & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

// Validate and append UTF-8 prefix from pending_bytes; returns bytes consumed.
// Implements Unicode Standard §3.9 Substitution of Maximal Subparts (matching
// WHATWG UTF-8, Rust String::from_utf8_lossy, Python errors='replace', and HF tokenizers).
// Invariant: if return value < buf.size(), the remaining suffix buf[ret..n) is guaranteed
// to be a single valid incomplete UTF-8 prefix of length 1..3 bytes.
size_t flush_valid_utf8(std::string_view buf, std::string& out) {
    size_t i = 0;
    const size_t n = buf.size();
    const char* data = buf.data();
    while (i < n) {
        const auto b0 = static_cast<uint8_t>(data[i]);
        if (b0 < 0x80u) {
            const size_t run_start = i++;
            while (i < n && static_cast<uint8_t>(data[i]) < 0x80u) {
                ++i;
            }
            out.append(data + run_start, i - run_start);
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 2 > n) break;  // Hold back incomplete 2-byte sequence (1 byte left).
            const auto b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                out.append(data + i, 2);
                i += 2;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) break;  // Hold back 1-byte prefix.
            const auto b1 = static_cast<uint8_t>(data[i + 1]);
            const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                             : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + 3 > n) break;  // Hold back 2-byte valid prefix.
            const auto b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b2 & 0xC0u) == 0x80u) {
                out.append(data + i, 3);
                i += 3;
            } else {
                // Maximal subpart is the 2-byte valid prefix [b0, b1].
                out.append("\xEF\xBF\xBD", 3);
                i += 2;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) break;  // Hold back 1-byte prefix.
            const auto b1 = static_cast<uint8_t>(data[i + 1]);
            const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                             : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + 2 >= n) break;  // Hold back 2-byte valid prefix.
            const auto b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b2 & 0xC0u) != 0x80u) {
                // Maximal subpart is the 2-byte valid prefix [b0, b1].
                out.append("\xEF\xBF\xBD", 3);
                i += 2;
                continue;
            }
            if (i + 4 > n) break;  // Hold back 3-byte valid prefix.
            const auto b3 = static_cast<uint8_t>(data[i + 3]);
            if ((b3 & 0xC0u) == 0x80u) {
                out.append(data + i, 4);
                i += 4;
            } else {
                // Maximal subpart is the 3-byte valid prefix [b0, b1, b2].
                out.append("\xEF\xBF\xBD", 3);
                i += 3;
            }
            continue;
        }
        // Invalid lead byte (0x80..0xC1, 0xF5..0xFF).
        out.append("\xEF\xBF\xBD", 3);
        ++i;
    }
    return i;
}

// ============================================================================
// RFC 8259 JSON helpers backed by shared q4::engine::json
// Used for Qwen4 JSON/XML tool-call parsing, validation, and chat formatting.
// ============================================================================

inline int clamp_json_depth(size_t max_depth) noexcept {
    const size_t clamped = (max_depth == 0) ? 1u : max_depth;
    return static_cast<int>(std::min<size_t>(
        clamped, static_cast<size_t>(std::numeric_limits<int>::max())));
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return sv;
}

// Coerce an XML <parameter=...> value to a valid json::Value according to optional schema type.
json::Value coerce_xml_param_value(std::string_view raw,
                                   std::string_view schema_type,
                                   size_t max_depth) {
    if (schema_type == "string") {
        return json::Value(std::string(raw));
    }
    const std::string_view trimmed = trim_ws(raw);
    if (trimmed.empty()) {
        return json::Value(std::string(raw));
    }
    const int depth_limit = clamp_json_depth(max_depth);
    auto try_parse = [&](json::Value& parsed) -> bool {
        return json::parse(trimmed, parsed, nullptr, depth_limit);
    };
    if (schema_type == "boolean") {
        json::Value p;
        if (try_parse(p) && p.is_bool()) return p;
        return json::Value(std::string(raw));
    }
    if (schema_type == "integer") {
        json::Value p;
        if (try_parse(p) && p.is_int()) return p;
        return json::Value(std::string(raw));
    }
    if (schema_type == "number") {
        json::Value p;
        if (try_parse(p) && p.is_number()) return p;
        return json::Value(std::string(raw));
    }
    if (schema_type == "object") {
        json::Value p;
        if (try_parse(p) && p.is_object()) return p;
        return json::Value(std::string(raw));
    }
    if (schema_type == "array") {
        json::Value p;
        if (try_parse(p) && p.is_array()) return p;
        return json::Value(std::string(raw));
    }
    if (schema_type == "null") {
        json::Value p;
        if (try_parse(p) && p.is_null()) return p;
        return json::Value(std::string(raw));
    }

    // No explicit schema type: auto-parse JSON object/array/bool/null/exact-number if unambiguous.
    const char first = trimmed.front();
    if (first == '{' || first == '[' || trimmed == "true" || trimmed == "false" ||
        trimmed == "null" || first == '-' || (first >= '0' && first <= '9')) {
        json::Value p;
        if (try_parse(p) && !p.is_string()) {
            // Only coerce numbers when raw itself had no surrounding whitespace padding.
            if (!p.is_number() || trimmed.size() == raw.size()) {
                return p;
            }
        }
    }
    return json::Value(std::string(raw));
}

bool extract_json_tool_call_obj(const json::Value& obj,
                                size_t max_depth,
                                ParsedToolCall& out) {
    if (!obj.is_object()) return false;

    const json::Value* fn_obj = &obj;
    std::string call_id;
    if (const auto* id_val = obj.find("id")) {
        if (const auto* id_str = id_val->as_string(); id_str && !id_str->empty()) {
            call_id = *id_str;
        }
    }
    if (const auto* nested_fn = obj.find("function")) {
        if (!nested_fn->is_object()) return false;
        fn_obj = nested_fn;
    }

    const auto* name_val = fn_obj->find("name");
    if (!name_val || !name_val->is_string()) return false;
    const std::string_view trimmed_name = trim_ws(*name_val->as_string());
    if (trimmed_name.empty()) return false;

    const json::Value* args_val = fn_obj->find("arguments");
    if (!args_val) {
        args_val = fn_obj->find("parameters");
    }

    std::string canonical_args;
    if (!args_val || args_val->is_null()) {
        canonical_args = "{}";
    } else if (args_val->is_object()) {
        canonical_args.reserve(64);
        json::dump_into(*args_val, canonical_args, /*spaced=*/false);
    } else if (args_val->is_string()) {
        const std::string_view inner = trim_ws(*args_val->as_string());
        if (inner.empty()) {
            canonical_args = "{}";
        } else {
            json::Value parsed_inner;
            if (!json::parse(inner, parsed_inner, nullptr, clamp_json_depth(max_depth)) ||
                !parsed_inner.is_object()) {
                return false;
            }
            canonical_args.reserve(inner.size() + 8);
            json::dump_into(parsed_inner, canonical_args, /*spaced=*/false);
        }
    } else {
        // Tool arguments must be a JSON object (or JSON-encoded object string / null).
        return false;
    }

    out.id = std::move(call_id);
    out.name = std::string(trimmed_name);
    out.arguments = std::move(canonical_args);
    out.format = ToolCallFormat::kJson;
    return true;
}

bool parse_qwen4_xml_tool_calls(std::string_view body,
                                const ToolParseOptions& options,
                                std::vector<ParsedToolCall>& out_calls) {
    // Normalize CRLF -> LF.
    std::string norm;
    norm.reserve(body.size());
    for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '\r' && i + 1 < body.size() && body[i + 1] == '\n') {
            norm.push_back('\n');
            ++i;
        } else {
            norm.push_back(body[i]);
        }
    }

    std::string_view s = trim_ws(norm);
    static constexpr std::string_view kFnOpen = "<function=";
    static constexpr std::string_view kFnClose = "</function>";
    static constexpr std::string_view kParamOpen = "<parameter=";
    static constexpr std::string_view kParamCloseNl = "\n</parameter>";
    static constexpr std::string_view kParamCloseBare = "</parameter>";

    if (!s.starts_with(kFnOpen)) return false;

    std::vector<ParsedToolCall> parsed;
    size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == '\n' || s[pos] == ' ' || s[pos] == '\t')) ++pos;
        if (pos >= s.size()) break;
        if (!s.substr(pos).starts_with(kFnOpen)) return false;

        const size_t name_start = pos + kFnOpen.size();
        const size_t gt_pos = s.find('>', name_start);
        if (gt_pos == std::string_view::npos) return false;
        const std::string_view raw_name = trim_ws(s.substr(name_start, gt_pos - name_start));
        if (raw_name.empty()) return false;
        // Reject unclosed tags or embedded angle brackets/newlines in function name.
        if (raw_name.find('\n') != std::string_view::npos ||
            raw_name.find('<') != std::string_view::npos) {
            return false;
        }

        size_t pcur = gt_pos + 1;
        if (pcur < s.size() && s[pcur] == '\n') ++pcur;

        const std::unordered_map<std::string, std::string>* fn_param_types = nullptr;
        if (auto it = options.param_types.find(std::string(raw_name));
            it != options.param_types.end()) {
            fn_param_types = &it->second;
        }

        json::Value::Object args_obj;
        bool found_fn_close = false;
        while (pcur < s.size()) {
            while (pcur < s.size() && s[pcur] == '\n') ++pcur;
            if (pcur >= s.size()) break;
            if (s.substr(pcur).starts_with(kFnClose)) {
                pcur += kFnClose.size();
                found_fn_close = true;
                break;
            }
            if (!s.substr(pcur).starts_with(kParamOpen)) return false;

            const size_t key_start = pcur + kParamOpen.size();
            const size_t key_gt = s.find('>', key_start);
            if (key_gt == std::string_view::npos) return false;
            const std::string_view key_sv = s.substr(key_start, key_gt - key_start);
            if (key_sv.empty() || key_sv.find('\n') != std::string_view::npos) return false;
            const std::string key(key_sv);

            size_t val_start = key_gt + 1;
            if (val_start >= s.size() || s[val_start] != '\n') return false;
            ++val_start;

            // Handle empty parameter: <parameter=k>\n</parameter>
            size_t close_pos = std::string_view::npos;
            size_t next_pos = std::string_view::npos;
            if (s.substr(val_start).starts_with(kParamCloseBare)) {
                const size_t after = val_start + kParamCloseBare.size();
                if (after == s.size() || s[after] == '\n' ||
                    s.substr(after).starts_with(kFnClose)) {
                    close_pos = val_start;
                    next_pos = after;
                }
            }
            if (close_pos == std::string_view::npos) {
                size_t search = val_start;
                while (search <= s.size()) {
                    const size_t cand = s.find(kParamCloseNl, search);
                    if (cand == std::string_view::npos) break;
                    const size_t after = cand + kParamCloseNl.size();
                    if (after == s.size() || s[after] == '\n' ||
                        s.substr(after).starts_with(kFnClose)) {
                        close_pos = cand;
                        next_pos = after;
                        break;
                    }
                    search = cand + 1;
                }
            }
            if (close_pos == std::string_view::npos) return false;

            const std::string_view raw_val = s.substr(val_start, close_pos - val_start);
            std::string_view schema_type;
            if (fn_param_types) {
                if (auto pit = fn_param_types->find(key); pit != fn_param_types->end()) {
                    schema_type = pit->second;
                }
            }
            json::Value::upsert(
                args_obj, key, coerce_xml_param_value(raw_val, schema_type, options.max_json_depth));
            pcur = next_pos;
        }
        if (!found_fn_close) return false;

        ParsedToolCall tc;
        tc.name = std::string(raw_name);
        tc.arguments.reserve(64);
        json::dump_into(json::Value(std::move(args_obj)), tc.arguments, /*spaced=*/false);
        tc.format = ToolCallFormat::kQwen4Xml;
        parsed.push_back(std::move(tc));
        pos = pcur;
    }

    if (parsed.empty()) return false;
    for (auto& tc : parsed) {
        out_calls.push_back(std::move(tc));
    }
    return true;
}

bool append_json_tool_calls_from_value(const json::Value& val,
                                       size_t max_depth,
                                       std::vector<ParsedToolCall>& parsed) {
    if (val.is_object()) {
        ParsedToolCall tc;
        if (!extract_json_tool_call_obj(val, max_depth, tc)) return false;
        parsed.push_back(std::move(tc));
        return true;
    }
    if (val.is_array()) {
        const auto& arr = *val.as_array();
        if (arr.empty()) return false;
        for (const auto& item : arr) {
            ParsedToolCall tc;
            if (!extract_json_tool_call_obj(item, max_depth, tc)) return false;
            parsed.push_back(std::move(tc));
        }
        return true;
    }
    return false;
}

bool parse_json_tool_calls(std::string_view body,
                           const ToolParseOptions& options,
                           std::vector<ParsedToolCall>& out_calls) {
    std::string_view s = trim_ws(body);
    // Strip optional balanced markdown code fence (```json ... ``` or ``` ... ```).
    if (s.starts_with("```")) {
        const size_t nl = s.find('\n');
        if (nl != std::string_view::npos) {
            std::string_view inner = s.substr(nl + 1);
            inner = trim_ws(inner);
            if (inner.ends_with("```")) {
                inner.remove_suffix(3);
                s = trim_ws(inner);
            }
        }
    }
    if (s.empty() || (s.front() != '{' && s.front() != '[')) return false;

    const int depth_limit = clamp_json_depth(options.max_json_depth);
    std::vector<ParsedToolCall> parsed;

    // Fast path: single JSON object or array (covers >99.9% of tool calls).
    {
        json::Value val;
        if (json::parse(s, val, nullptr, depth_limit)) {
            if (!append_json_tool_calls_from_value(val, options.max_json_depth, parsed) ||
                parsed.empty()) {
                return false;
            }
            for (auto& tc : parsed) {
                out_calls.push_back(std::move(tc));
            }
            return true;
        }
    }

    // Multi-value path: adjacent top-level JSON objects/arrays separated by ASCII whitespace.
    size_t pos = 0;
    const size_t n = s.size();
    while (pos < n) {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
        if (pos >= n) break;
        if (s[pos] != '{' && s[pos] != '[') return false;

        const size_t start = pos;
        bool in_string = false;
        bool escaped = false;
        size_t depth = 0;
        size_t end = std::string_view::npos;
        for (size_t i = start; i < n; ++i) {
            const char c = s[i];
            if (in_string) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_string = false;
                }
                continue;
            }
            if (c == '"') {
                in_string = true;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                if (depth == 0) return false;
                --depth;
                if (depth == 0) {
                    end = i + 1;
                    break;
                }
            }
        }
        if (end == std::string_view::npos) return false;
        const std::string_view slice = s.substr(start, end - start);
        if (start == 0 && end == n) {
            // Single value already failed fast-path json::parse above.
            return false;
        }
        json::Value val;
        if (!json::parse(slice, val, nullptr, depth_limit) ||
            !append_json_tool_calls_from_value(val, options.max_json_depth, parsed)) {
            return false;
        }
        pos = end;
    }

    if (parsed.empty()) return false;
    for (auto& tc : parsed) {
        out_calls.push_back(std::move(tc));
    }
    return true;
}

// Find matching </tool_call> starting at body_start, respecting JSON string literals
// (so literal "</tool_call>" inside a JSON string value does not prematurely close the tag)
// and XML </function>\s*</tool_call> endings.
size_t find_matching_tool_call_close(std::string_view text, size_t body_start) noexcept {
    static constexpr std::string_view kToolClose = "</tool_call>";
    static constexpr std::string_view kFnClose = "</function>";
    const size_t n = text.size();

    // Peek past leading whitespace (and optional ```json\n fence) to detect JSON vs XML.
    size_t probe = body_start;
    while (probe < n && (text[probe] == ' ' || text[probe] == '\t' ||
                         text[probe] == '\r' || text[probe] == '\n')) {
        ++probe;
    }
    if (probe + 3 <= n && text.substr(probe, 3) == "```") {
        const size_t nl = text.find('\n', probe + 3);
        if (nl != std::string_view::npos) {
            probe = nl + 1;
            while (probe < n && (text[probe] == ' ' || text[probe] == '\t' ||
                                 text[probe] == '\r' || text[probe] == '\n')) {
                ++probe;
            }
        }
    }

    if (probe < n && (text[probe] == '{' || text[probe] == '[')) {
        // JSON-string-aware scan: skip over quoted strings and track nesting depth.
        bool in_string = false;
        bool escaped = false;
        int depth = 0;
        for (size_t i = probe; i < n; ++i) {
            const char c = text[i];
            if (in_string) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_string = false;
                }
                continue;
            }
            if (c == '"') {
                in_string = true;
                continue;
            }
            if (c == '{' || c == '[') {
                ++depth;
                continue;
            }
            if (c == '}' || c == ']') {
                if (depth > 0) --depth;
                continue;
            }
            if (depth == 0 && c == '<' && i + kToolClose.size() <= n &&
                text.substr(i, kToolClose.size()) == kToolClose) {
                return i;
            }
        }
        return std::string_view::npos;
    }

    if (probe < n && text.substr(probe).starts_with("<function=")) {
        // XML mode: prefer </function> followed by optional whitespace + </tool_call>,
        // so literal "</tool_call>" inside an XML parameter value stays intact.
        size_t search = probe;
        while (search < n) {
            const size_t fn_end = text.find(kFnClose, search);
            if (fn_end == std::string_view::npos) break;
            size_t after = fn_end + kFnClose.size();
            while (after < n && (text[after] == ' ' || text[after] == '\t' ||
                                 text[after] == '\r' || text[after] == '\n')) {
                ++after;
            }
            if (after + kToolClose.size() <= n &&
                text.substr(after, kToolClose.size()) == kToolClose) {
                return after;
            }
            search = fn_end + kFnClose.size();
        }
    }

    return text.find(kToolClose, body_start);
}

// Reorder consecutive role=="tool" runs to match preceding assistant tool_calls[].id
// (exact match with chat_template.jinja lines 119-160).
std::vector<size_t> build_chat_message_order(std::span<const ChatMessage> messages) {
    std::vector<size_t> order;
    order.reserve(messages.size());
    std::vector<std::string_view> call_ids;
    std::vector<std::pair<size_t, size_t>> pending;  // (position, msg_idx)
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& item : pending) {
            order.push_back(item.second);
        }
        pending.clear();
        unresolved = false;
    };

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& msg = messages[i];
        if (msg.role != "tool") {
            flush_pending();
            if (msg.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : msg.tool_calls) {
                    if (!tc.id.empty()) {
                        call_ids.push_back(tc.id);
                    }
                }
            }
            order.push_back(i);
        } else {
            size_t match_pos = std::numeric_limits<size_t>::max();
            if (!msg.tool_call_id.empty()) {
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == msg.tool_call_id) {
                        match_pos = k;
                        break;
                    }
                }
            }
            if (match_pos == std::numeric_limits<size_t>::max()) {
                unresolved = true;
            }
            pending.emplace_back(match_pos, i);
        }
    }
    flush_pending();
    return order;
}

std::string_view resolve_chat_effort(const ChatFormatOptions& options) {
    const std::string_view raw_effort = options.reasoning_effort;
    const bool valid_effort =
        raw_effort == "xhigh" || raw_effort == "high" || raw_effort == "low" || raw_effort == "off";
    if (!options.strict_validation) {
        if (options.enable_thinking.has_value() && !*options.enable_thinking) {
            return "off";
        }
        return valid_effort ? raw_effort : std::string_view("high");
    }
    if (!raw_effort.empty() && !valid_effort) {
        throw std::invalid_argument("unsupported reasoning_effort: " + std::string(raw_effort));
    }
    if (!options.enable_thinking.has_value()) {
        return raw_effort.empty() ? std::string_view("high") : raw_effort;
    }
    if (*options.enable_thinking) {
        if (raw_effort == "off") {
            throw std::invalid_argument(
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
        }
        return raw_effort.empty() ? std::string_view("high") : raw_effort;
    }
    if (!raw_effort.empty() && raw_effort != "off") {
        throw std::invalid_argument(
            "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
            std::string(raw_effort) + ".");
    }
    return "off";
}

void append_tools_prompt_block(std::string& out, std::span<const std::string_view> tools_json) {
    out.append(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const std::string_view t : tools_json) {
        out.append(t);
        out.push_back('\n');
    }
    out.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
}

void format_assistant_tool_call_xml_body(const ToolCall& tc,
                                         bool strict_validation,
                                         std::string& out) {
    out.append("<function=");
    out.append(tc.name);
    out.append(">\n");
    const std::string_view trimmed_args = trim_ws(tc.arguments);
    if (!trimmed_args.empty()) {
        json::Value parsed;
        if (json::parse(trimmed_args, parsed, nullptr, 64) && parsed.is_object()) {
            for (const auto& [k, v] : *parsed.as_object()) {
                out.append("<parameter=");
                out.append(k);
                out.append(">\n");
                if (v.is_string()) {
                    out.append(*v.as_string());
                } else {
                    json::dump_into(v, out, /*spaced=*/false);
                }
                out.append("\n</parameter>\n");
            }
        } else if (strict_validation) {
            throw std::invalid_argument("tool_call arguments must be a valid JSON object");
        } else {
            out.append("<parameter=>\n");
            out.append(tc.arguments);
            out.append("\n</parameter>\n");
        }
    }
    out.append("</function>\n");
}

// Single source of truth for Qwen4 ChatML template rendering and anti-injection tokenization.
// Shared by Qwen4Tokenizer::format_chat_messages, Qwen4Tokenizer::encode_chat_messages_into,
// and Qwen4ChatAdapter::encode_chat_request.
template <typename EmitStructuralFn, typename EmitDataFn>
void visit_qwen4_chat_template(std::span<const ChatMessage> messages,
                               std::span<const std::string_view> tools_json,
                               const ChatFormatOptions& options,
                               EmitStructuralFn&& emit_structural,
                               EmitDataFn&& emit_data) {
    const std::string_view effort = resolve_chat_effort(options);
    const std::vector<size_t> order = build_chat_message_order(messages);

    size_t last_user_pos = 0;
    bool has_user = false;
    if (!options.preserve_thinking) {
        for (size_t pos = 0; pos < order.size(); ++pos) {
            if (messages[order[pos]].role == "user") {
                last_user_pos = pos;
                has_user = true;
            }
        }
    }

    if (options.emit_reasoning_system_prompt || !tools_json.empty()) {
        emit_structural("<|im_start|>system\n");
        if (options.emit_reasoning_system_prompt) {
            char effort_buf[64];
            static constexpr std::string_view kPrefix = "Reasoning effort is set to ";
            const size_t total = kPrefix.size() + effort.size() + 1;
            if (total <= sizeof(effort_buf)) {
                std::memcpy(effort_buf, kPrefix.data(), kPrefix.size());
                std::memcpy(effort_buf + kPrefix.size(), effort.data(), effort.size());
                effort_buf[kPrefix.size() + effort.size()] = '.';
                emit_data(std::string_view(effort_buf, total));
            } else {
                std::string sys_line;
                sys_line.reserve(total);
                sys_line.append(kPrefix);
                sys_line.append(effort);
                sys_line.push_back('.');
                emit_data(sys_line);
            }
        }
        if (!tools_json.empty()) {
            if (options.special_tool_example_tags) {
                emit_structural("\n\n");
                emit_structural(
                    "# Tools\n\n"
                    "You may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n"
                    "<tools>\n");
                for (const std::string_view t : tools_json) {
                    emit_data(t);
                    emit_structural("\n");
                }
                emit_structural(
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                emit_structural("<tool_call>\n");
                emit_data(
                    "<function={function-name}>\n"
                    "<parameter={parameter-name}>\n"
                    "{parameter-value}\n"
                    "</parameter>\n"
                    "</function>\n");
                emit_structural("</tool_call>");
            } else {
                std::string tools_block;
                append_tools_prompt_block(tools_block, tools_json);
                emit_data(tools_block);
            }
        }
        emit_structural("<|im_end|>\n");
    }

    std::string tc_body;
    for (size_t pos = 0; pos < order.size(); ++pos) {
        const auto& msg = messages[order[pos]];
        const std::string_view role = (msg.role == "developer") ? std::string_view("system")
                                                                : std::string_view(msg.role);
        if (role == "system" || role == "user") {
            emit_structural(role == "system" ? "<|im_start|>system\n" : "<|im_start|>user\n");
            emit_data(msg.content);
            emit_structural("<|im_end|>\n");
        } else if (role == "assistant") {
            const bool strip_reasoning =
                !options.preserve_thinking && has_user && pos < last_user_pos;
            const std::string_view reasoning =
                strip_reasoning ? std::string_view{} : trim_ws(msg.reasoning_content);
            const std::string_view content = trim_ws(msg.content);
            emit_structural("<|im_start|>assistant\n<think>");
            emit_data(reasoning);
            emit_structural("</think>");
            emit_data(content);
            for (const auto& tc : msg.tool_calls) {
                emit_structural("<tool_call>\n");
                tc_body.clear();
                tc_body.reserve(64 + tc.name.size() + tc.arguments.size());
                format_assistant_tool_call_xml_body(tc, options.strict_validation, tc_body);
                emit_data(tc_body);
                emit_structural("</tool_call>");
            }
            emit_structural("<|im_end|>\n");
        } else if (role == "tool") {
            emit_structural("<|im_start|>tool\n");
            if (options.wrap_tool_responses &&
                !trim_ws(msg.content).starts_with("<tool_response>")) {
                emit_structural("<tool_response>");
                emit_data("\n");
                emit_data(msg.content);
                emit_data("\n");
                emit_structural("</tool_response>");
                emit_data("\n");
            } else {
                emit_data(msg.content);
                emit_data("\n");
            }
            emit_structural("<|im_end|>\n");
        } else if (!options.strict_validation) {
            emit_structural("<|im_start|>user\n");
            emit_data(msg.content);
            emit_structural("<|im_end|>\n");
        } else {
            throw std::invalid_argument("unsupported chat message role: " + msg.role);
        }
    }

    if (options.add_generation_prompt) {
        if (effort == "off") {
            emit_structural("<|im_start|>assistant\n<think></think>");
        } else {
            emit_structural("<|im_start|>assistant\n<think>");
        }
    }
}

// ============================================================================
// Thread-local BPE scratch workspace & L2-resident exact piece cache
// (100% lock-free, thread-safe, bounded ~152 KiB/thread, exact byte-verified keys)
// ============================================================================

struct BpeNode {
    int32_t id;
    int32_t prev;
    int32_t next;
    bool alive;
};

struct BpeCandidate {
    uint32_t rank;
    int32_t left;
    int32_t right;
    int32_t left_id;
    int32_t right_id;
    int32_t merged_id;
    bool operator>(const BpeCandidate& other) const noexcept {
        if (rank != other.rank) return rank > other.rank;
        return left > other.left;
    }
};

struct alignas(64) BpeSmallCacheSlot {
    uint64_t uid_and_tag = 0;  // (uint64_t(tok_uid) << 32) | uint32_t(hash >> 32)
    uint8_t key_len = 0;
    uint8_t val_len = 0;
    char key[30]{};
    int32_t vals[6]{};
};
static_assert(sizeof(BpeSmallCacheSlot) == 64, "small BPE cache slot must fit in 1 cache line");

struct alignas(64) BpeLongCacheSlot {
    uint64_t uid_and_tag = 0;
    uint16_t key_len = 0;
    uint16_t val_len = 0;
    char key[164]{};
    int32_t vals[52]{};
};
static_assert(sizeof(BpeLongCacheSlot) == 384, "long BPE cache slot is 6 cache lines");

struct ThreadLocalBpeScratch {
    static constexpr size_t kSmallSlots = 2048;  // 128 KiB
    static constexpr size_t kSmallMask = kSmallSlots - 1;
    static constexpr size_t kLongSlots = 64;     // 24 KiB (152 KiB total)
    static constexpr size_t kLongMask = kLongSlots - 1;
    static constexpr size_t kMaxRetainedNodesCap = 4096;
    static constexpr size_t kMaxRetainedHeapCap = 8192;

    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> heap;
    std::vector<BpeSmallCacheSlot> small_cache;
    std::vector<BpeLongCacheSlot> long_cache;
    bool has_small_spill = false;

    void ensure_caches() {
        if (small_cache.empty()) {
            small_cache.resize(kSmallSlots);
        }
        if (long_cache.empty()) {
            long_cache.resize(kLongSlots);
        }
    }

    void trim_oversized_work_buffers() noexcept {
        if (nodes.capacity() > kMaxRetainedNodesCap) {
            std::vector<BpeNode>().swap(nodes);
        }
        if (heap.capacity() > kMaxRetainedHeapCap) {
            std::vector<BpeCandidate>().swap(heap);
        }
    }
};

template <typename TokenT>
struct TokenSink {
    static constexpr size_t kBufCap = 1024;
    std::vector<TokenT>& out;
    size_t count = 0;
    TokenT buf[kBufCap];

    explicit TokenSink(std::vector<TokenT>& target) noexcept : out(target) {}

    inline void push(int64_t id) {
        buf[count++] = static_cast<TokenT>(id);
        if (count == kBufCap) [[unlikely]] {
            flush();
        }
    }

    inline void push_i32_n(const int32_t* vals, size_t n) {
        if (count + n < kBufCap) [[likely]] {
            if constexpr (std::is_same_v<TokenT, int32_t>) {
                std::memcpy(buf + count, vals, n * sizeof(int32_t));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    buf[count + i] = static_cast<TokenT>(vals[i]);
                }
            }
            count += n;
            return;
        }
        flush();
        if (n < kBufCap) {
            if constexpr (std::is_same_v<TokenT, int32_t>) {
                std::memcpy(buf, vals, n * sizeof(int32_t));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    buf[i] = static_cast<TokenT>(vals[i]);
                }
            }
            count = n;
        } else {
            const size_t base = out.size();
            out.resize(base + n);
            TokenT* dst = out.data() + base;
            if constexpr (std::is_same_v<TokenT, int32_t>) {
                std::memcpy(dst, vals, n * sizeof(int32_t));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<TokenT>(vals[i]);
                }
            }
        }
    }

    void flush() {
        if (count == 0) return;
        const size_t base = out.size();
        out.resize(base + count);
        std::memcpy(out.data() + base, buf, count * sizeof(TokenT));
        count = 0;
    }
};

inline ThreadLocalBpeScratch& get_bpe_scratch() {
    thread_local ThreadLocalBpeScratch scratch;
    return scratch;
}

inline uint32_t next_tokenizer_uid() noexcept {
    static std::atomic<uint32_t> g_uid{1};
    uint32_t v = g_uid.fetch_add(1, std::memory_order_relaxed);
    if (v == 0) v = g_uid.fetch_add(1, std::memory_order_relaxed);
    return v;
}

}  // namespace

// ============================================================================
// Qwen4Tokenizer::Impl
// ============================================================================

struct Qwen4Tokenizer::Impl {
    enum TokenFlags : uint8_t {
        TF_VALID = 1u << 0,
        TF_SPECIAL = 1u << 1,
        TF_ADDED = 1u << 2,
        TF_VALID_UTF8 = 1u << 3,
    };

    // Single 8-byte packed token descriptor (fits in one cache line for decode hot paths).
    struct TokenEntry {
        static constexpr uint32_t kLenMask = 0x0FFFFFFFu;
        static constexpr uint32_t kFlagsShift = 28u;

        uint32_t offset = 0;
        uint32_t len_and_flags = 0;

        static constexpr TokenEntry make(uint32_t off, uint32_t len, uint8_t flags) noexcept {
            return TokenEntry{off, (len & kLenMask) | (uint32_t(flags & 0x0Fu) << kFlagsShift)};
        }
        uint32_t length() const noexcept { return len_and_flags & kLenMask; }
        uint8_t flags() const noexcept { return static_cast<uint8_t>(len_and_flags >> kFlagsShift); }
    };
    static_assert(sizeof(TokenEntry) == 8, "TokenEntry must be 8 bytes");

    struct BytesSlot {
        int32_t id = -1;
        uint32_t hash_tag = 0;
    };

    uint32_t tok_uid = 0;

    // Contiguous raw byte buffer pool storing all base & added vocab tokens.
    std::string raw_arena;
    std::vector<TokenEntry> id_table;  // Indexed by token ID (0 .. total_vocab_size - 1).

    // Flat open-addressing hash map: raw byte string_view -> token ID with hash tag filter.
    std::vector<BytesSlot> bytes_table;
    size_t bytes_mask = 0;
    size_t max_base_token_len = 0;

    // Compact 8-byte packed merge table when base_span_count < 2^20 and num_merges < 2^20:
    //   slot == 0 => empty
    //   slot != 0 => (left_id:20) | (right_id:20 << 20) | ((rank + 1):24 << 40)
    // Halves L3 footprint (4 MiB vs 8 MiB) and doubles entries per cache line (8 vs 4).
    std::vector<uint64_t> packed_merge_table;
    std::vector<int32_t> rank_to_merged_id;
    bool use_packed_merges = false;

    // Fallback 16-byte merge table for > 1M vocab/merges.
    std::vector<MergeEntry> merge_table;
    size_t merge_mask = 0;

    // Direct lookup for single-byte tokens (0..255) and fast 2-byte tables (shared read-only).
    std::array<int32_t, 256> byte_token_id{};
    bool all_256_bytes_present = false;
    std::vector<int32_t> direct_pair_id;         // 65536 entries (256 KiB): exact 2-byte piece result or -1.
    std::array<uint64_t, 1024> byte_pair_bits{}; // 8 KiB L1 bitset: 1 iff (b0, b1) has a BPE merge rule.
    std::vector<uint32_t> byte_pair_rank;        // 65536 entries (256 KiB): merge rank for (b0, b1) or UINT32_MAX.

    // Compact CSR byte Trie for O(token_len) longest-match special/added token scanning
    // (eliminates O(2048) linear memcmp scan on O200k while retaining SIMD memchr fast-skip).
    struct SpecialTrieNode {
        uint32_t edge_offset = 0;
        uint16_t edge_count = 0;
        uint16_t pad = 0;
        int64_t token_id = -1;
    };
    static_assert(sizeof(SpecialTrieNode) == 16, "SpecialTrieNode must be 16 bytes");

    std::vector<AddedToken> added_tokens;
    std::array<uint8_t, 256> added_first_byte_mask{};
    int single_added_first_byte = -1;  // >= 0 when all added tokens share one first byte (SIMD memchr).
    std::array<uint32_t, 256> special_trie_root_child{};  // 0 = absent; else index in special_trie_nodes.
    std::vector<SpecialTrieNode> special_trie_nodes;
    std::vector<uint8_t> special_trie_edge_bytes;
    std::vector<uint32_t> special_trie_edge_child;

    PretokenizerKind pretokenizer_kind = PretokenizerKind::Qwen4;
    bool ignore_merges = false;
    size_t base_vocab_size = 0;
    size_t total_vocab_size = 0;
    size_t num_merges = 0;
    int64_t bos_id = -1;
    int64_t eos_id = kDefaultEosTokenId;
    int64_t eot_id = -1;
    int64_t im_start_id = kDefaultImStartTokenId;
    int64_t im_end_id = kDefaultImEndTokenId;
    int64_t think_start_id = -1;
    int64_t think_end_id = -1;
    int64_t tool_call_start_id = -1;
    int64_t tool_call_end_id = -1;
    int64_t tool_response_start_id = -1;
    int64_t tool_response_end_id = -1;

    Impl() : tok_uid(next_tokenizer_uid()) {
        byte_token_id.fill(-1);
        byte_pair_bits.fill(0);
        added_first_byte_mask.fill(0);
        special_trie_root_child.fill(0);
    }

    std::string_view token_bytes(int32_t id) const noexcept {
        const TokenEntry e = id_table[static_cast<size_t>(id)];
        return std::string_view(raw_arena.data() + e.offset, e.length());
    }

    int32_t find_raw_token_hashed(std::string_view sv, uint64_t h) const noexcept {
        if (bytes_table.empty()) return -1;
        const auto tag = static_cast<uint32_t>(h >> 32);
        const size_t len = sv.size();
        const char* p = sv.data();
        const char* arena = raw_arena.data();
        const TokenEntry* ids = id_table.data();
        const BytesSlot* table = bytes_table.data();
        const size_t mask = bytes_mask;
        size_t slot = static_cast<size_t>(h) & mask;
        for (;;) {
            const BytesSlot bs = table[slot];
            if (bs.id < 0) return -1;
            if (bs.hash_tag == tag) {
                const TokenEntry te = ids[static_cast<size_t>(bs.id)];
                if (te.length() == len && eq_bytes_fast(arena + te.offset, p, len)) {
                    return bs.id;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    int32_t find_raw_token(std::string_view sv) const noexcept {
        if (bytes_table.empty()) return -1;
        return find_raw_token_hashed(sv, hash_bytes(sv));
    }

    inline uint32_t find_merge_rank(int32_t left_id, int32_t right_id) const noexcept {
        if (use_packed_merges) [[likely]] {
            const uint64_t key40 = uint64_t(static_cast<uint32_t>(left_id)) |
                                   (uint64_t(static_cast<uint32_t>(right_id)) << 20);
            const uint64_t* table = packed_merge_table.data();
            const size_t mask = merge_mask;
            size_t slot = static_cast<size_t>(hash_u64(key40)) & mask;
            for (;;) {
                const uint64_t entry = table[slot];
                if (entry == 0ULL) return UINT32_MAX;
                if ((entry & 0xFFFFFFFFFFULL) == key40) {
                    return static_cast<uint32_t>((entry >> 40) - 1ULL);
                }
                slot = (slot + 1) & mask;
            }
        }
        if (merge_table.empty()) return UINT32_MAX;
        const uint64_t key = (uint64_t(static_cast<uint32_t>(left_id)) << 32) |
                             uint64_t(static_cast<uint32_t>(right_id));
        size_t slot = static_cast<size_t>(hash_u64(key)) & merge_mask;
        for (;;) {
            const MergeEntry& e = merge_table[slot];
            if (e.pair_key == UINT64_MAX) return UINT32_MAX;
            if (e.pair_key == key) return e.rank;
            slot = (slot + 1) & merge_mask;
        }
    }

    bool build_bytes_table(size_t max_base_id) {
        bool unique = true;
        const size_t cap = next_pow2(std::max<size_t>(16, base_vocab_size * 2));
        bytes_table.assign(cap, BytesSlot{});
        bytes_mask = cap - 1;
        max_base_token_len = 0;
        for (size_t id = 0; id < max_base_id; ++id) {
            if ((id_table[id].flags() & TF_VALID) == 0) continue;
            const std::string_view sv = token_bytes(static_cast<int32_t>(id));
            if (sv.size() > max_base_token_len) max_base_token_len = sv.size();
            const uint64_t h = hash_bytes(sv);
            const auto tag = static_cast<uint32_t>(h >> 32);
            size_t slot = static_cast<size_t>(h) & bytes_mask;
            while (bytes_table[slot].id >= 0) {
                if (bytes_table[slot].hash_tag == tag && token_bytes(bytes_table[slot].id) == sv) {
                    unique = false;
                }
                slot = (slot + 1) & bytes_mask;
            }
            bytes_table[slot] = BytesSlot{static_cast<int32_t>(id), tag};
            if (sv.size() == 1) {
                byte_token_id[static_cast<uint8_t>(sv[0])] = static_cast<int32_t>(id);
            }
        }
        all_256_bytes_present = true;
        for (int b = 0; b < 256; ++b) {
            if (byte_token_id[static_cast<size_t>(b)] < 0) {
                all_256_bytes_present = false;
                break;
            }
        }
        return unique;
    }

    void build_merge_table(const std::vector<RawMergeEntry>& raw_merges, std::string_view arena,
                           size_t base_span_count, bool unique_vocab) {
        packed_merge_table.clear();
        merge_table.clear();
        rank_to_merged_id.clear();
        byte_pair_bits.fill(0);
        byte_pair_rank.clear();
        direct_pair_id.clear();
        use_packed_merges = false;
        merge_mask = 0;
        num_merges = raw_merges.size();

        if (!raw_merges.empty()) {
            const size_t cap = next_pow2(raw_merges.size() * 2);
            merge_mask = cap - 1;
            rank_to_merged_id.resize(raw_merges.size(), -1);
            use_packed_merges = (base_span_count <= (1u << 20)) && (raw_merges.size() < (1u << 20));
            if (use_packed_merges) {
                packed_merge_table.assign(cap, 0ULL);
            } else {
                merge_table.assign(cap, MergeEntry{});
            }
            // Resolve only after the entire JSON has been validated. Vocab
            // may follow merges, and duplicate spellings require first-ID lookup.
            const auto resolve = [&](std::string_view part) {
                if (unique_vocab && part.size() == 1) {
                    return byte_token_id[static_cast<uint8_t>(part[0])];
                }
                return find_raw_token(part);
            };
            size_t start = 0;
            int32_t previous = -1;
            uint32_t rank = 0;
            for (const auto [split, end] : raw_merges) {
                const auto a = arena.substr(start, split - start);
                const auto b = arena.substr(split, end - split);
                const auto concat = arena.substr(start, end - start);
                start = end;
                const int32_t id_a = resolve(a);
                const int32_t id_b = resolve(b);
                if (id_a < 0 || id_b < 0) {
                    throw std::runtime_error("merge references token missing from vocab");
                }
                // HF commonly groups alternate splits of the same token
                // together and emits these groups in ascending vocab order.
                int32_t merged_id = -1;
                if (unique_vocab && previous >= 0) {
                    const size_t next = static_cast<size_t>(previous) + 1;
                    if (token_bytes(previous) == concat) {
                        merged_id = previous;
                    } else if (next < base_span_count && (id_table[next].flags() & TF_VALID) &&
                               token_bytes(static_cast<int32_t>(next)) == concat) {
                        merged_id = static_cast<int32_t>(next);
                    }
                }
                if (merged_id < 0) merged_id = find_raw_token(concat);
                previous = merged_id;
                if (merged_id < 0) {
                    throw std::runtime_error("merged token missing from vocab");
                }
                rank_to_merged_id[rank] = merged_id;
                if (use_packed_merges) {
                    const uint64_t key40 = uint64_t(static_cast<uint32_t>(id_a)) |
                                           (uint64_t(static_cast<uint32_t>(id_b)) << 20);
                    size_t slot = static_cast<size_t>(hash_u64(key40)) & merge_mask;
                    while (packed_merge_table[slot] != 0ULL &&
                           (packed_merge_table[slot] & 0xFFFFFFFFFFULL) != key40) {
                        slot = (slot + 1) & merge_mask;
                    }
                    if (packed_merge_table[slot] == 0ULL) {
                        packed_merge_table[slot] = key40 | ((uint64_t(rank) + 1ULL) << 40);
                    }
                } else {
                    const uint64_t key = (uint64_t(static_cast<uint32_t>(id_a)) << 32) |
                                         uint64_t(static_cast<uint32_t>(id_b));
                    size_t slot = static_cast<size_t>(hash_u64(key)) & merge_mask;
                    while (merge_table[slot].pair_key != UINT64_MAX && merge_table[slot].pair_key != key) {
                        slot = (slot + 1) & merge_mask;
                    }
                    if (merge_table[slot].pair_key == UINT64_MAX) {
                        merge_table[slot] = MergeEntry{key, merged_id, rank};
                    }
                }
                ++rank;
            }
        }

        // Precompute O(1) 2-byte tables when all 256 byte tokens exist (always true for ByteLevel BPE).
        if (all_256_bytes_present) {
            direct_pair_id.assign(65536, -1);
            byte_pair_rank.assign(65536, UINT32_MAX);
            if (ignore_merges && max_base_token_len >= 2) {
                for (size_t id = 0; id < base_span_count; ++id) {
                    if ((id_table[id].flags() & TF_VALID) == 0) continue;
                    const TokenEntry te = id_table[id];
                    if (te.length() == 2) {
                        const auto b0 = static_cast<uint8_t>(raw_arena[te.offset]);
                        const auto b1 = static_cast<uint8_t>(raw_arena[te.offset + 1]);
                        const size_t pair_idx = (static_cast<size_t>(b0) << 8) | b1;
                        if (direct_pair_id[pair_idx] < 0) {
                            direct_pair_id[pair_idx] = static_cast<int32_t>(id);
                        }
                    }
                }
            }
            for (size_t b0 = 0; b0 < 256; ++b0) {
                const int32_t id0 = byte_token_id[b0];
                for (size_t b1 = 0; b1 < 256; ++b1) {
                    const uint32_t r = find_merge_rank(id0, byte_token_id[b1]);
                    if (r != UINT32_MAX) {
                        const size_t pair_idx = (b0 << 8) | b1;
                        byte_pair_rank[pair_idx] = r;
                        byte_pair_bits[pair_idx >> 6] |= (1ULL << (pair_idx & 63u));
                        if (!ignore_merges) {
                            direct_pair_id[pair_idx] = rank_to_merged_id[r];
                        }
                    }
                }
            }
        }
    }

    inline uint32_t find_trie_child(const SpecialTrieNode& nd, uint8_t ch) const noexcept {
        const uint32_t off = nd.edge_offset;
        const uint16_t cnt = nd.edge_count;
        const uint8_t* bytes = special_trie_edge_bytes.data() + off;
        if (cnt == 1) {
            return (bytes[0] == ch) ? special_trie_edge_child[off] : 0u;
        }
        if (cnt <= 16) {
            for (uint16_t j = 0; j < cnt; ++j) {
                if (bytes[j] == ch) return special_trie_edge_child[off + j];
                if (bytes[j] > ch) return 0u;
            }
            return 0u;
        }
        uint16_t lo = 0;
        uint16_t hi = cnt;
        while (lo < hi) {
            const uint16_t mid = static_cast<uint16_t>(lo + ((hi - lo) >> 1));
            if (bytes[mid] < ch) {
                lo = static_cast<uint16_t>(mid + 1);
            } else {
                hi = mid;
            }
        }
        if (lo < cnt && bytes[lo] == ch) {
            return special_trie_edge_child[off + lo];
        }
        return 0u;
    }

    inline bool match_special_trie(const char* data,
                                   size_t n,
                                   size_t pos,
                                   uint32_t first_node,
                                   int64_t& out_id,
                                   size_t& out_len) const noexcept {
        uint32_t node = first_node;
        int64_t best_id = -1;
        size_t best_len = 0;
        if (special_trie_nodes[node].token_id >= 0) {
            best_id = special_trie_nodes[node].token_id;
            best_len = 1;
        }
        size_t k = 1;
        while (pos + k < n) {
            const SpecialTrieNode& nd = special_trie_nodes[node];
            if (nd.edge_count == 0) break;
            const uint32_t next = find_trie_child(nd, static_cast<uint8_t>(data[pos + k]));
            if (next == 0u) break;
            node = next;
            ++k;
            if (special_trie_nodes[node].token_id >= 0) {
                best_id = special_trie_nodes[node].token_id;
                best_len = k;
            }
        }
        if (best_len > 0) {
            out_id = best_id;
            out_len = best_len;
            return true;
        }
        return false;
    }

    void build_added_index() {
        added_first_byte_mask.fill(0);
        special_trie_root_child.fill(0);
        special_trie_nodes.clear();
        special_trie_edge_bytes.clear();
        special_trie_edge_child.clear();
        single_added_first_byte = -1;
        bos_id = -1;
        eot_id = -1;
        think_start_id = -1;
        think_end_id = -1;
        tool_call_start_id = -1;
        tool_call_end_id = -1;
        tool_response_start_id = -1;
        tool_response_end_id = -1;
        bool has_endoftext = false;
        bool has_im_end = false;
        int64_t end_of_text_id = -1;
        int64_t hy_start_id = -1;
        int64_t hy_end_id = -1;
        int distinct_first_bytes = 0;
        int last_first_byte = -1;

        struct TempTrieNode {
            std::vector<std::pair<uint8_t, uint32_t>> children;
            int64_t token_id = -1;
        };
        std::vector<TempTrieNode> temp_nodes;
        temp_nodes.reserve(std::max<size_t>(16, added_tokens.size() * 6));
        temp_nodes.emplace_back();  // Node 0 = root.

        for (const auto& at : added_tokens) {
            if (at.content.empty()) continue;
            const auto fb = static_cast<uint8_t>(at.content[0]);
            if (!added_first_byte_mask[fb]) {
                added_first_byte_mask[fb] = 1;
                ++distinct_first_bytes;
                last_first_byte = static_cast<int>(fb);
            }
            if (at.content == "<|endoftext|>") { eos_id = at.id; has_endoftext = true; }
            else if (at.content == "<|end_of_text|>") end_of_text_id = at.id;
            else if (at.content == "<|eot|>") eot_id = at.id;
            else if (at.content == "<|begin_of_text|>") bos_id = at.id;
            else if (at.content == "<|im_start|>") im_start_id = at.id;
            else if (at.content == "<|im_end|>") { im_end_id = at.id; has_im_end = true; }
            else if (at.content == "<think>") think_start_id = at.id;
            else if (at.content == "</think>") think_end_id = at.id;
            else if (at.content == "<tool_call>") tool_call_start_id = at.id;
            else if (at.content == "</tool_call>") tool_call_end_id = at.id;
            else if (at.content == "<tool_response>") tool_response_start_id = at.id;
            else if (at.content == "</tool_response>") tool_response_end_id = at.id;
            else if (at.content == "<｜hy_start:opensource｜>") hy_start_id = at.id;
            else if (at.content == "<｜hy_end:opensource｜>") hy_end_id = at.id;
            else if (at.content == "<think:opensource>" && think_start_id < 0) think_start_id = at.id;
            else if (at.content == "</think:opensource>" && think_end_id < 0) think_end_id = at.id;
            else if (at.content == "<tool_call:opensource>" && tool_call_start_id < 0) tool_call_start_id = at.id;
            else if (at.content == "</tool_call:opensource>" && tool_call_end_id < 0) tool_call_end_id = at.id;
            else if (at.content == "<tool_response:opensource>" && tool_response_start_id < 0) tool_response_start_id = at.id;
            else if (at.content == "</tool_response:opensource>" && tool_response_end_id < 0) tool_response_end_id = at.id;

            uint32_t cur = 0;
            for (char ch : at.content) {
                const auto b = static_cast<uint8_t>(ch);
                auto& kids = temp_nodes[cur].children;
                uint32_t next = 0;
                for (const auto& kv : kids) {
                    if (kv.first == b) {
                        next = kv.second;
                        break;
                    }
                }
                if (next == 0) {
                    next = static_cast<uint32_t>(temp_nodes.size());
                    kids.emplace_back(b, next);
                    temp_nodes.emplace_back();
                }
                cur = next;
            }
            if (temp_nodes[cur].token_id < 0 || at.id < temp_nodes[cur].token_id) {
                temp_nodes[cur].token_id = at.id;
            }
        }

        if (bos_id < 0 && hy_start_id >= 0) {
            bos_id = hy_start_id;
        }
        if (!has_endoftext) {
            if (end_of_text_id >= 0) {
                eos_id = end_of_text_id;
            } else if (eot_id >= 0) {
                eos_id = eot_id;
            } else if (hy_end_id >= 0) {
                eos_id = hy_end_id;
            }
        }
        if (!has_im_end && !has_endoftext &&
            (end_of_text_id >= 0 || eot_id >= 0 || hy_end_id >= 0)) {
            im_end_id = -1;
        }
        if (distinct_first_bytes == 1) {
            single_added_first_byte = last_first_byte;
        }

        // Flatten temporary Trie into contiguous CSR arrays for cache-friendly O(token_len) lookup.
        special_trie_nodes.resize(temp_nodes.size());
        size_t total_edges = 0;
        for (const auto& tn : temp_nodes) {
            total_edges += tn.children.size();
        }
        special_trie_edge_bytes.reserve(total_edges);
        special_trie_edge_child.reserve(total_edges);

        for (size_t i = 0; i < temp_nodes.size(); ++i) {
            auto& kids = temp_nodes[i].children;
            std::sort(kids.begin(), kids.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            special_trie_nodes[i].edge_offset = static_cast<uint32_t>(special_trie_edge_bytes.size());
            special_trie_nodes[i].edge_count = static_cast<uint16_t>(kids.size());
            special_trie_nodes[i].token_id = temp_nodes[i].token_id;
            for (const auto& [b, child] : kids) {
                special_trie_edge_bytes.push_back(b);
                special_trie_edge_child.push_back(child);
                if (i == 0) {
                    special_trie_root_child[b] = child;
                }
            }
        }
    }

    template <typename TokenT>
    void encode_bpe_piece(std::string_view piece, TokenSink<TokenT>& sink,
                          ThreadLocalBpeScratch& scratch) const {
        const size_t len = piece.size();
        if (len == 0) return;

        // Fast path 1: single byte (O(1) L1 lookup; avoids hashing & cache pollution).
        if (len == 1) {
            const int32_t id = byte_token_id[static_cast<uint8_t>(piece[0])];
            if (id < 0) {
                throw std::runtime_error("missing single-byte token in vocabulary");
            }
            sink.push(id);
            return;
        }

        // Fast path 2: 2-byte piece (O(1) direct table; avoids hashing & small_cache pollution).
        if (len == 2 && all_256_bytes_present) [[likely]] {
            const auto b0 = static_cast<uint8_t>(piece[0]);
            const auto b1 = static_cast<uint8_t>(piece[1]);
            const int32_t pid = direct_pair_id[(static_cast<size_t>(b0) << 8) | b1];
            if (pid >= 0) {
                sink.push(pid);
            } else {
                sink.push(byte_token_id[b0]);
                sink.push(byte_token_id[b1]);
            }
            return;
        }

        // Compute 64-bit hash once for both L2 piece cache and ignore_merges bytes_table lookup.
        const uint64_t h = hash_bytes(piece);
        const uint64_t uid_tag = (static_cast<uint64_t>(tok_uid) << 32) | (h >> 32);

        // Fast path 3: L2-resident exact thread-local BPE piece cache (single 64-bit tag + inline eq).
        if (len <= 30) {
            const auto& slot = scratch.small_cache[static_cast<size_t>(h) &
                                                   ThreadLocalBpeScratch::kSmallMask];
            if (slot.uid_and_tag == uid_tag && slot.key_len == len &&
                eq_bytes_fast(slot.key, piece.data(), len)) {
                if (slot.val_len == 1) [[likely]] {
                    sink.push(slot.vals[0]);
                } else {
                    sink.push_i32_n(slot.vals, slot.val_len);
                }
                return;
            }
            if (scratch.has_small_spill) [[unlikely]] {
                const auto& lslot = scratch.long_cache[static_cast<size_t>(h) &
                                                       ThreadLocalBpeScratch::kLongMask];
                if (lslot.uid_and_tag == uid_tag && lslot.key_len == len &&
                    eq_bytes_fast(lslot.key, piece.data(), len)) {
                    sink.push_i32_n(lslot.vals, lslot.val_len);
                    return;
                }
            }
        } else if (len <= 164) {
            const auto& lslot = scratch.long_cache[static_cast<size_t>(h) &
                                                   ThreadLocalBpeScratch::kLongMask];
            if (lslot.uid_and_tag == uid_tag && lslot.key_len == len &&
                eq_bytes_fast(lslot.key, piece.data(), len)) {
                sink.push_i32_n(lslot.vals, lslot.val_len);
                return;
            }
        }

        auto store_cache_i32 = [&](const int32_t* vals, size_t produced) {
            if (len <= 30 && produced <= 6) {
                auto& slot = scratch.small_cache[static_cast<size_t>(h) &
                                                 ThreadLocalBpeScratch::kSmallMask];
                slot.uid_and_tag = uid_tag;
                slot.key_len = static_cast<uint8_t>(len);
                slot.val_len = static_cast<uint8_t>(produced);
                std::memcpy(slot.key, piece.data(), len);
                for (size_t i = 0; i < produced; ++i) {
                    slot.vals[i] = vals[i];
                }
            } else if (len <= 164 && produced <= 52) {
                if (len <= 30) scratch.has_small_spill = true;
                auto& lslot = scratch.long_cache[static_cast<size_t>(h) &
                                                 ThreadLocalBpeScratch::kLongMask];
                lslot.uid_and_tag = uid_tag;
                lslot.key_len = static_cast<uint16_t>(len);
                lslot.val_len = static_cast<uint16_t>(produced);
                std::memcpy(lslot.key, piece.data(), len);
                for (size_t i = 0; i < produced; ++i) {
                    lslot.vals[i] = vals[i];
                }
            }
        };

        // Fast path 4: ignore_merges checks whole piece directly in vocab (skip if > max_base_token_len).
        if (ignore_merges && len <= max_base_token_len) {
            const int32_t direct = find_raw_token_hashed(piece, h);
            if (direct >= 0) {
                sink.push(direct);
                store_cache_i32(&direct, 1);
                return;
            }
        }

        // Fallback 2-byte piece when !all_256_bytes_present.
        if (len == 2) {
            const int32_t id0 = byte_token_id[static_cast<uint8_t>(piece[0])];
            const int32_t id1 = byte_token_id[static_cast<uint8_t>(piece[1])];
            if (id0 < 0 || id1 < 0) {
                throw std::runtime_error("missing single-byte token in vocabulary");
            }
            if (!ignore_merges) {
                const uint32_t r = find_merge_rank(id0, id1);
                if (r != UINT32_MAX) {
                    const int32_t mid = rank_to_merged_id[r];
                    sink.push(mid);
                    store_cache_i32(&mid, 1);
                    return;
                }
            }
            const int32_t pair[2] = {id0, id1};
            sink.push_i32_n(pair, 2);
            store_cache_i32(pair, 2);
            return;
        }

        // Fast path 5: small pieces (<= 64 bytes) use stack arrays with L1 byte-pair bitset
        // initialization and cached pair ranks (only 2 adjacent pairs re-hashed per merge).
        if (len <= 64) {
            // The loops below fill all len symbols and len - 1 ranks before merging.
            std::array<int32_t, 64> syms;
            std::array<uint32_t, 64> ranks;
            uint32_t best_rank = UINT32_MAX;
            size_t best_pos = 0;

            if (all_256_bytes_present) [[likely]] {
                const auto* p = reinterpret_cast<const uint8_t*>(piece.data());
                syms[0] = byte_token_id[p[0]];
                for (size_t i = 0; i + 1 < len; ++i) {
                    syms[i + 1] = byte_token_id[p[i + 1]];
                    const size_t pair_idx = (static_cast<size_t>(p[i]) << 8) | p[i + 1];
                    if ((byte_pair_bits[pair_idx >> 6] & (1ULL << (pair_idx & 63u))) != 0ULL) {
                        const uint32_t r = byte_pair_rank[pair_idx];
                        ranks[i] = r;
                        if (r < best_rank) {
                            best_rank = r;
                            best_pos = i;
                        }
                    } else {
                        ranks[i] = UINT32_MAX;
                    }
                }
            } else {
                for (size_t i = 0; i < len; ++i) {
                    const int32_t id = byte_token_id[static_cast<uint8_t>(piece[i])];
                    if (id < 0) {
                        throw std::runtime_error("missing single-byte token in vocabulary");
                    }
                    syms[i] = id;
                }
                for (size_t i = 0; i + 1 < len; ++i) {
                    const uint32_t r = find_merge_rank(syms[i], syms[i + 1]);
                    ranks[i] = r;
                    if (r < best_rank) {
                        best_rank = r;
                        best_pos = i;
                    }
                }
            }

            size_t count = len;
            while (best_rank != UINT32_MAX) {
                syms[best_pos] = rank_to_merged_id[best_rank];
                for (size_t i = best_pos + 1; i + 1 < count; ++i) {
                    syms[i] = syms[i + 1];
                }
                for (size_t i = best_pos; i + 2 < count; ++i) {
                    ranks[i] = ranks[i + 1];
                }
                --count;
                if (count <= 1) break;
                if (best_pos > 0) {
                    ranks[best_pos - 1] = find_merge_rank(syms[best_pos - 1], syms[best_pos]);
                }
                if (best_pos + 1 < count) {
                    ranks[best_pos] = find_merge_rank(syms[best_pos], syms[best_pos + 1]);
                }
                best_rank = UINT32_MAX;
                best_pos = 0;
                for (size_t i = 0; i + 1 < count; ++i) {
                    if (ranks[i] < best_rank) {
                        best_rank = ranks[i];
                        best_pos = i;
                    }
                }
            }
            sink.push_i32_n(syms.data(), count);
            store_cache_i32(syms.data(), count);
            return;
        }

        // General O(n log n) BPE using reusable thread-local doubly-linked list + min-heap.
        auto& nodes = scratch.nodes;
        auto& heap = scratch.heap;
        nodes.resize(len);
        heap.clear();
        if (heap.capacity() < len * 2) {
            heap.reserve(len * 2);
        }

        const auto* p = reinterpret_cast<const uint8_t*>(piece.data());
        for (size_t i = 0; i < len; ++i) {
            const int32_t id = byte_token_id[p[i]];
            if (id < 0) {
                throw std::runtime_error("missing single-byte token in vocabulary");
            }
            nodes[i] = BpeNode{
                id,
                static_cast<int32_t>(i) - 1,
                (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1,
                true,
            };
        }

        const std::greater<BpeCandidate> cmp{};
        for (size_t i = 0; i + 1 < len; ++i) {
            uint32_t r = UINT32_MAX;
            if (all_256_bytes_present) [[likely]] {
                const size_t pair_idx = (static_cast<size_t>(p[i]) << 8) | p[i + 1];
                if ((byte_pair_bits[pair_idx >> 6] & (1ULL << (pair_idx & 63u))) != 0ULL) {
                    r = byte_pair_rank[pair_idx];
                }
            } else {
                r = find_merge_rank(nodes[i].id, nodes[i + 1].id);
            }
            if (r != UINT32_MAX) {
                heap.push_back(BpeCandidate{
                    r,
                    static_cast<int32_t>(i),
                    static_cast<int32_t>(i + 1),
                    nodes[i].id,
                    nodes[i + 1].id,
                    rank_to_merged_id[r],
                });
            }
        }
        std::make_heap(heap.begin(), heap.end(), cmp);

        auto push_pair = [&](int32_t l, int32_t r_node) {
            if (l < 0 || r_node < 0) return;
            const int32_t id_l = nodes[static_cast<size_t>(l)].id;
            const int32_t id_r = nodes[static_cast<size_t>(r_node)].id;
            const uint32_t rank = find_merge_rank(id_l, id_r);
            if (rank != UINT32_MAX) {
                heap.push_back(BpeCandidate{rank, l, r_node, id_l, id_r, rank_to_merged_id[rank]});
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        };

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            const BpeCandidate c = heap.back();
            heap.pop_back();
            BpeNode& ln = nodes[static_cast<size_t>(c.left)];
            BpeNode& rn = nodes[static_cast<size_t>(c.right)];
            if (!ln.alive || !rn.alive) continue;
            if (ln.next != c.right) continue;
            if (ln.id != c.left_id || rn.id != c.right_id) continue;

            ln.id = c.merged_id;
            ln.next = rn.next;
            rn.alive = false;
            if (ln.next >= 0) {
                nodes[static_cast<size_t>(ln.next)].prev = c.left;
            }
            push_pair(ln.prev, c.left);
            push_pair(c.left, ln.next);
        }

        if (len <= 164) {
            int32_t produced_vals[52];
            size_t produced = 0;
            bool fits = true;
            for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
                if (nodes[static_cast<size_t>(cur)].alive) {
                    const int32_t id = nodes[static_cast<size_t>(cur)].id;
                    sink.push(id);
                    if (produced < 52) {
                        produced_vals[produced++] = id;
                    } else {
                        fits = false;
                    }
                }
            }
            if (fits) {
                store_cache_i32(produced_vals, produced);
            }
        } else {
            for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
                if (nodes[static_cast<size_t>(cur)].alive) {
                    sink.push(nodes[static_cast<size_t>(cur)].id);
                }
            }
            scratch.trim_oversized_work_buffers();
        }
    }

    template <typename TokenT>
    void encode_plain(std::string_view text, TokenSink<TokenT>& sink,
                      ThreadLocalBpeScratch& scratch) const {
        if (pretokenizer_kind == PretokenizerKind::Hy41) {
            pretokenize_hy41_callback(text, [&](std::string_view piece) {
                encode_bpe_piece(piece, sink, scratch);
            });
        } else if (pretokenizer_kind == PretokenizerKind::O200k) {
            pretokenize_o200k_callback(text, [&](std::string_view piece) {
                encode_bpe_piece(piece, sink, scratch);
            });
        } else {
            pretokenize_callback(text, [&](std::string_view piece) {
                encode_bpe_piece(piece, sink, scratch);
            });
        }
    }

    // Match leftmost-longest added token starting at or after pos in O(token_len) via CSR Trie.
    template <typename TokenT>
    void encode_with_special(std::string_view text, TokenSink<TokenT>& sink,
                             ThreadLocalBpeScratch& scratch) const {
        const size_t n = text.size();
        const char* data = text.data();
        size_t chunk_start = 0;
        size_t i = 0;
        if (single_added_first_byte >= 0) {
            const auto lead_u8 = static_cast<uint8_t>(single_added_first_byte);
            const char lead = static_cast<char>(lead_u8);
            const uint32_t first_node = special_trie_root_child[lead_u8];
            while (i < n) {
                const size_t pos = text.find(lead, i);
                if (pos == std::string_view::npos) break;
                int64_t matched_id = -1;
                size_t matched_len = 0;
                if (first_node != 0u &&
                    match_special_trie(data, n, pos, first_node, matched_id, matched_len)) {
                    if (pos > chunk_start) {
                        encode_plain(text.substr(chunk_start, pos - chunk_start), sink, scratch);
                    }
                    sink.push(matched_id);
                    i = pos + matched_len;
                    chunk_start = i;
                    continue;
                }
                i = pos + 1;
            }
        } else {
            while (i < n) {
                const auto fb = static_cast<uint8_t>(data[i]);
                if (added_first_byte_mask[fb]) {
                    const uint32_t first_node = special_trie_root_child[fb];
                    int64_t matched_id = -1;
                    size_t matched_len = 0;
                    if (first_node != 0u &&
                        match_special_trie(data, n, i, first_node, matched_id, matched_len)) {
                        if (i > chunk_start) {
                            encode_plain(text.substr(chunk_start, i - chunk_start), sink, scratch);
                        }
                        sink.push(matched_id);
                        i += matched_len;
                        chunk_start = i;
                        continue;
                    }
                }
                ++i;
            }
        }
        if (chunk_start < n) {
            encode_plain(text.substr(chunk_start, n - chunk_start), sink, scratch);
        }
    }

    template <typename TokenT>
    void encode_chat_messages_impl(std::span<const ChatMessage> messages,
                                   std::span<const std::string_view> tools_json,
                                   std::vector<TokenT>& out,
                                   const ChatFormatOptions& options) const {
        if (!options.anti_injection) {
            std::string formatted;
            size_t est_bytes = 256 + messages.size() * 64;
            for (const std::string_view t : tools_json) est_bytes += t.size() + 2;
            for (const auto& m : messages) {
                est_bytes += m.content.size() + m.reasoning_content.size();
                for (const auto& tc : m.tool_calls) {
                    est_bytes += tc.name.size() + tc.arguments.size() + 64;
                }
            }
            formatted.reserve(est_bytes);
            auto append_text = [&](std::string_view s) { formatted.append(s); };
            visit_qwen4_chat_template(messages, tools_json, options, append_text, append_text);
            if (formatted.empty()) return;
            const size_t est = out.size() + formatted.size() / 2 + 64;
            if (out.capacity() < est) {
                out.reserve(est);
            }
            ThreadLocalBpeScratch& scratch = get_bpe_scratch();
            scratch.ensure_caches();
            TokenSink<TokenT> sink(out);
            if (!added_tokens.empty()) {
                encode_with_special(formatted, sink, scratch);
            } else {
                encode_plain(formatted, sink, scratch);
            }
            sink.flush();
            return;
        }

        size_t est_bytes = 128 + messages.size() * 32;
        for (const std::string_view t : tools_json) est_bytes += t.size() + 2;
        for (const auto& m : messages) {
            est_bytes += m.content.size() + m.reasoning_content.size();
            for (const auto& tc : m.tool_calls) {
                est_bytes += tc.name.size() + tc.arguments.size() + 64;
            }
        }
        const size_t est_tokens = out.size() + est_bytes / 2 + 64;
        if (out.capacity() < est_tokens) {
            out.reserve(est_tokens);
        }

        ThreadLocalBpeScratch& scratch = get_bpe_scratch();
        scratch.ensure_caches();
        TokenSink<TokenT> sink(out);
        const bool has_added = !added_tokens.empty();

        auto emit_structural = [&](std::string_view s) {
            if (s.empty()) return;
            if (has_added) {
                encode_with_special(s, sink, scratch);
            } else {
                encode_plain(s, sink, scratch);
            }
        };
        auto emit_data = [&](std::string_view s) {
            if (s.empty()) return;
            encode_plain(s, sink, scratch);
        };

        visit_qwen4_chat_template(messages, tools_json, options, emit_structural, emit_data);
        sink.flush();
    }
};

// ============================================================================
// Qwen4Tokenizer lifecycle & loading
// ============================================================================

Qwen4Tokenizer::Qwen4Tokenizer() = default;
Qwen4Tokenizer::~Qwen4Tokenizer() = default;
Qwen4Tokenizer::Qwen4Tokenizer(Qwen4Tokenizer&&) noexcept = default;
Qwen4Tokenizer& Qwen4Tokenizer::operator=(Qwen4Tokenizer&&) noexcept = default;

bool Qwen4Tokenizer::is_loaded() const noexcept {
    return impl_ != nullptr;
}

Qwen4Tokenizer Qwen4Tokenizer::from_file(const std::string& tokenizer_json_path) {
    namespace fs = std::filesystem;
    fs::path path(tokenizer_json_path);
    if (fs::is_directory(path)) {
        const fs::path direct = path / "tokenizer.json";
        const fs::path compat = path / "tokenizer-compat" / "tokenizer.json";
        if (fs::is_regular_file(direct)) {
            path = direct;
        } else if (fs::is_regular_file(compat)) {
            path = compat;
        } else {
            throw std::runtime_error("tokenizer.json not found in directory: " +
                                     tokenizer_json_path);
        }
    }

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("failed to open tokenizer.json: " + path.string());
    }
    const std::streamsize size = ifs.tellg();
    if (size < 0) {
        throw std::runtime_error("failed to stat tokenizer.json: " + path.string());
    }
    auto buf = std::make_unique_for_overwrite<char[]>(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (size > 0 && !ifs.read(buf.get(), size)) {
        throw std::runtime_error("failed to read tokenizer.json: " + path.string());
    }
    return from_json_string({buf.get(), static_cast<size_t>(size)});
}

namespace {

struct PretokenizerSignature {
    bool has_hy41_cjk_split = false;
    bool has_hy41_punct_rule = false;
    bool has_n13 = false;
    bool has_lu = false;
};

void scan_pretokenizer_pattern(std::string_view pat, PretokenizerSignature& sig) noexcept {
    // Hy4.1 CJK/Kana Split rule: [\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+
    if (pat.find("\xE4\xB8\x80-\xE9\xBE\xA5") != std::string_view::npos ||
        pat.find("\xE3\x81\x80-\xE3\x82\x9F") != std::string_view::npos) {
        sig.has_hy41_cjk_split = true;
    }
    // Hy4.1 punctuation/symbol Split rule: [\p{P}\p{S}] / \p{L}\p{P}\p{S}
    if (pat.find("[\\p{P}\\p{S}]") != std::string_view::npos ||
        pat.find("\\p{L}\\p{P}\\p{S}") != std::string_view::npos) {
        sig.has_hy41_punct_rule = true;
    }
    if (pat.find("\\p{N}{1,3}") != std::string_view::npos) {
        sig.has_n13 = true;
    }
    if (pat.find("\\p{Lu}") != std::string_view::npos) {
        sig.has_lu = true;
    }
}

void collect_pretokenizer_signature(JsonReader& r,
                                    std::string& scratch,
                                    PretokenizerSignature& sig,
                                    size_t depth = 0) {
    if (depth > 32) {
        r.skip_value();
        return;
    }
    const char c = r.peek();
    if (c == '"') {
        r.read_string(scratch);
        scan_pretokenizer_pattern(scratch, sig);
        return;
    }
    if (c == '{') {
        r.expect('{');
        if (r.consume('}')) return;
        std::string key;
        for (;;) {
            r.read_string(key);
            r.expect(':');
            if (key == "Regex" && r.peek() == '"') {
                r.read_string(scratch);
                scan_pretokenizer_pattern(scratch, sig);
            } else {
                collect_pretokenizer_signature(r, scratch, sig, depth + 1);
            }
            if (r.consume('}')) break;
            r.expect(',');
        }
        return;
    }
    if (c == '[') {
        r.expect('[');
        if (r.consume(']')) return;
        for (;;) {
            collect_pretokenizer_signature(r, scratch, sig, depth + 1);
            if (r.consume(']')) break;
            r.expect(',');
        }
        return;
    }
    r.skip_value();
}

PretokenizerKind detect_pretokenizer_kind(JsonReader& r, std::string& scratch) {
    PretokenizerSignature sig;
    collect_pretokenizer_signature(r, scratch, sig, 0);
    if (sig.has_hy41_cjk_split || sig.has_hy41_punct_rule) {
        return PretokenizerKind::Hy41;
    }
    if (sig.has_n13 || sig.has_lu) {
        return PretokenizerKind::O200k;
    }
    return PretokenizerKind::Qwen4;
}

}  // namespace

Qwen4Tokenizer Qwen4Tokenizer::from_json_string(std::string_view json_text) {
    auto impl = std::make_shared<Impl>();

    struct RawVocabEntry {
        uint32_t offset;
        uint32_t length;
        int64_t id;
    };
    std::vector<RawVocabEntry> raw_vocab;
    std::vector<RawMergeEntry> raw_merges;
    std::string merge_arena;
    std::vector<AddedToken> added_tokens;
    std::string vocab_arena;
    vocab_arena.reserve(std::min<size_t>(json_text.size() / 4, 4u * 1024u * 1024u));
    std::string key;
    std::string tmp;

    JsonReader r(json_text);
    r.expect('{');
    if (!r.consume('}')) {
        for (;;) {
            r.read_string(key);
            r.expect(':');
            if (key == "added_tokens") {
                r.expect('[');
                if (!r.consume(']')) {
                    std::string akey;
                    for (;;) {
                        r.expect('{');
                        AddedToken at;
                        if (!r.consume('}')) {
                            for (;;) {
                                r.read_string(akey);
                                r.expect(':');
                                if (akey == "id") {
                                    at.id = r.read_int();
                                } else if (akey == "content") {
                                    r.read_string(at.content);
                                } else if (akey == "special") {
                                    at.special = r.read_bool();
                                } else {
                                    r.skip_value();
                                }
                                if (r.consume('}')) break;
                                r.expect(',');
                            }
                        }
                        if (at.id >= 0 && !at.content.empty()) {
                            if (at.id > INT32_MAX) {
                                throw std::runtime_error("added token ID out of int32 range");
                            }
                            added_tokens.push_back(std::move(at));
                        }
                        if (r.consume(']')) break;
                        r.expect(',');
                    }
                }
            } else if (key == "pre_tokenizer") {
                impl->pretokenizer_kind = detect_pretokenizer_kind(r, tmp);
            } else if (key == "model") {
                r.expect('{');
                if (!r.consume('}')) {
                    std::string mkey;
                    for (;;) {
                        r.read_string(mkey);
                        r.expect(':');
                        if (mkey == "ignore_merges") {
                            impl->ignore_merges = r.read_bool();
                        } else if (mkey == "vocab") {
                            raw_vocab.reserve(250000);
                            r.expect('{');
                            if (!r.consume('}')) {
                                for (;;) {
                                    const auto token = r.read_string_view(tmp);
                                    r.expect(':');
                                    const int64_t id = r.read_int();
                                    if (id < 0 || id > INT32_MAX) {
                                        throw std::runtime_error("vocab token ID out of int32 range");
                                    }
                                    const size_t off = vocab_arena.size();
                                    if (!append_byte_level(token, vocab_arena)) {
                                        throw std::runtime_error(
                                            "vocab token contains non-ByteLevel character: " + std::string(token));
                                    }
                                    const size_t len = vocab_arena.size() - off;
                                    if (len > Impl::TokenEntry::kLenMask) {
                                        throw std::runtime_error("vocab token exceeds max supported length");
                                    }
                                    if (vocab_arena.size() > UINT32_MAX) {
                                        throw std::runtime_error(
                                            "tokenizer raw_arena exceeds uint32_t offset limit");
                                    }
                                    raw_vocab.push_back({static_cast<uint32_t>(off), static_cast<uint32_t>(len), id});
                                    if (r.consume('}')) break;
                                    r.expect(',');
                                }
                            }
                        } else if (mkey == "merges") {
                            raw_merges.reserve(std::min<size_t>(json_text.size() / 48, 500000));
                            merge_arena.reserve(std::min<size_t>(json_text.size() / 4, 8u << 20));
                            r.expect('[');
                            if (!r.consume(']')) {
                                std::string part_b;
                                for (;;) {
                                    std::string_view a, b;
                                    if (r.consume('[')) {
                                        a = r.read_string_view(tmp);
                                        r.expect(',');
                                        b = r.read_string_view(part_b);
                                        r.expect(']');
                                    } else {
                                        const auto pair = r.read_string_view(tmp);
                                        const size_t sp = pair.find(' ');
                                        if (sp == std::string_view::npos ||
                                            pair.find(' ', sp + 1) != std::string_view::npos) {
                                            throw std::runtime_error("malformed merge entry: " + std::string(pair));
                                        }
                                        a = pair.substr(0, sp);
                                        b = pair.substr(sp + 1);
                                    }
                                    if (!append_byte_level(a, merge_arena)) {
                                        throw std::runtime_error("non-ByteLevel character in merge");
                                    }
                                    const size_t split = merge_arena.size();
                                    if (!append_byte_level(b, merge_arena)) {
                                        throw std::runtime_error("non-ByteLevel character in merge");
                                    }
                                    raw_merges.push_back({split, merge_arena.size()});
                                    if (r.consume(']')) break;
                                    r.expect(',');
                                }
                            }
                        } else {
                            r.skip_value();
                        }
                        if (r.consume('}')) break;
                        r.expect(',');
                    }
                }
            } else {
                r.skip_value();
            }
            if (r.consume('}')) break;
            r.expect(',');
        }
    }
    r.ensure_eof();

    int64_t max_base_id = -1;
    for (const auto& e : raw_vocab) {
        if (e.id > max_base_id) max_base_id = e.id;
    }
    int64_t max_total_id = max_base_id;
    for (const auto& at : added_tokens) {
        if (at.id > max_total_id) max_total_id = at.id;
    }

    const size_t base_span_count = (max_base_id >= 0) ? static_cast<size_t>(max_base_id + 1) : 0;
    const size_t total_span_count = (max_total_id >= 0) ? static_cast<size_t>(max_total_id + 1) : 0;

    impl->raw_arena = std::move(vocab_arena);
    impl->id_table.assign(total_span_count, Impl::TokenEntry{});
    impl->base_vocab_size = raw_vocab.size();
    impl->total_vocab_size = total_span_count;

    for (const auto& e : raw_vocab) {
        const auto uid = static_cast<size_t>(e.id);
        uint8_t flags = Impl::TF_VALID;
        if (is_complete_valid_utf8(std::string_view(impl->raw_arena.data() + e.offset, e.length))) {
            flags |= Impl::TF_VALID_UTF8;
        }
        impl->id_table[uid] = Impl::TokenEntry::make(e.offset, e.length, flags);
    }

    // Build lookup tables for base vocab and merges BEFORE appending added-token bytes.
    const bool unique_vocab = impl->build_bytes_table(base_span_count);
    impl->build_merge_table(raw_merges, merge_arena, base_span_count, unique_vocab);

    // Append added token raw UTF-8 strings to contiguous buffer pool for O(1) decode.
    for (const auto& at : added_tokens) {
        if (at.content.size() > Impl::TokenEntry::kLenMask) {
            throw std::runtime_error("added token exceeds max supported length");
        }
        if (impl->raw_arena.size() > std::numeric_limits<uint32_t>::max() ||
            at.content.size() >
                std::numeric_limits<uint32_t>::max() - impl->raw_arena.size()) {
            throw std::runtime_error("tokenizer raw_arena exceeds uint32_t offset limit");
        }
        const auto uid = static_cast<size_t>(at.id);
        const auto off = static_cast<uint32_t>(impl->raw_arena.size());
        const auto len = static_cast<uint32_t>(at.content.size());
        impl->raw_arena.append(at.content);
        uint8_t flags = Impl::TF_VALID | Impl::TF_ADDED;
        if (at.special) flags |= Impl::TF_SPECIAL;
        if (is_complete_valid_utf8(at.content)) flags |= Impl::TF_VALID_UTF8;
        impl->id_table[uid] = Impl::TokenEntry::make(off, len, flags);
    }
    impl->added_tokens = std::move(added_tokens);
    impl->build_added_index();
    // Pad raw_arena with 16 zero bytes so decode_into's 8-byte fast-copy path
    // can safely copy short tokens in a single register load/store without UB.
    impl->raw_arena.append(16, '\0');

    Qwen4Tokenizer tok;
    tok.impl_ = std::move(impl);
    return tok;
}

// ============================================================================
// Encode / Decode / Metadata
// ============================================================================

void Qwen4Tokenizer::encode_into(std::string_view text,
                                 std::vector<int64_t>& out,
                                 bool parse_special) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    if (text.empty()) return;
    const size_t est = out.size() + text.size() / 2 + 64;
    if (out.capacity() < est) {
        out.reserve(est);
    }
    ThreadLocalBpeScratch& scratch = get_bpe_scratch();
    scratch.ensure_caches();
    TokenSink<int64_t> sink(out);
    if (parse_special && !impl_->added_tokens.empty()) {
        impl_->encode_with_special(text, sink, scratch);
    } else {
        impl_->encode_plain(text, sink, scratch);
    }
    sink.flush();
}

void Qwen4Tokenizer::encode_into(std::string_view text,
                                 std::vector<int32_t>& out,
                                 bool add_special) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    if (text.empty()) return;
    const size_t est = out.size() + text.size() / 2 + 64;
    if (out.capacity() < est) {
        // Appending many chat segments should not copy the full conversation each time.
        out.reserve(std::max(est, out.capacity() + out.capacity() / 2));
    }
    ThreadLocalBpeScratch& scratch = get_bpe_scratch();
    scratch.ensure_caches();
    TokenSink<int32_t> sink(out);
    if (add_special && !impl_->added_tokens.empty()) {
        impl_->encode_with_special(text, sink, scratch);
    } else {
        impl_->encode_plain(text, sink, scratch);
    }
    sink.flush();
}

std::vector<int64_t> Qwen4Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int64_t> out;
    encode_into(text, out, parse_special);
    return out;
}

bool Qwen4Tokenizer::decode_token_bytes(int64_t id, std::string& out_bytes,
                                        bool skip_special_tokens) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    if (id < 0 || static_cast<size_t>(id) >= impl_->id_table.size()) {
        return false;
    }
    const Impl::TokenEntry e = impl_->id_table[static_cast<size_t>(id)];
    const uint8_t flags = e.flags();
    if ((flags & Impl::TF_VALID) == 0) return false;
    if (skip_special_tokens && (flags & Impl::TF_SPECIAL) != 0) return false;
    out_bytes.append(impl_->raw_arena.data() + e.offset, e.length());
    return true;
}

void Qwen4Tokenizer::decode_into(std::span<const int64_t> ids,
                                 std::string& out,
                                 bool skip_special_tokens) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    if (ids.empty()) return;

    const Impl& im = *impl_;
    const Impl::TokenEntry* table = im.id_table.data();
    const size_t n = im.id_table.size();
    const char* arena = im.raw_arena.data();

    // Single-pass UTF-8-safe decode with direct pointer writes and 8-byte fast-copy:
    // avoids per-token std::string::append overhead and avoids a second pass/allocation
    // even when split 2/3/4-byte UTF-8 tokens appear in 64K-128K prompts.
    const size_t start_len = out.size();
    size_t write_pos = start_len;
    size_t buf_cap = start_len + ids.size() * 4 + 32;
    if (out.capacity() > buf_cap) {
        buf_cap = out.capacity();
    }
    out.resize(buf_cap);
    char* dst = out.data();

    auto ensure_room = [&](size_t needed) {
        if (write_pos + needed + 16 <= buf_cap) return;
        size_t new_cap = std::max(buf_cap * 2, write_pos + needed + 64);
        out.resize(new_cap);
        buf_cap = new_cap;
        dst = out.data();
    };

    std::string pending;
    std::string flushed;
    for (int64_t id : ids) {
        if (static_cast<uint64_t>(id) >= static_cast<uint64_t>(n)) continue;
        const Impl::TokenEntry e = table[static_cast<size_t>(id)];
        const uint8_t flags = e.flags();
        if ((flags & Impl::TF_VALID) == 0) continue;
        if (skip_special_tokens && (flags & Impl::TF_SPECIAL) != 0) continue;
        const char* tok_ptr = arena + e.offset;
        const uint32_t tok_len = e.length();
        if (pending.empty() && (flags & Impl::TF_VALID_UTF8) != 0) {
            if (tok_len <= 8 && write_pos + 16 <= buf_cap) {
                std::memcpy(dst + write_pos, tok_ptr, 8);
                write_pos += tok_len;
            } else {
                ensure_room(tok_len);
                std::memcpy(dst + write_pos, tok_ptr, tok_len);
                write_pos += tok_len;
            }
            continue;
        }
        pending.append(tok_ptr, tok_len);
        flushed.clear();
        const size_t consumed = flush_valid_utf8(pending, flushed);
        if (!flushed.empty()) {
            ensure_room(flushed.size());
            std::memcpy(dst + write_pos, flushed.data(), flushed.size());
            write_pos += flushed.size();
        }
        if (consumed == pending.size()) {
            pending.clear();
        } else if (consumed > 0) {
            pending.erase(0, consumed);
        }
    }
    if (!pending.empty()) {
        // Remaining bytes after flush_valid_utf8 are guaranteed to be a single valid
        // incomplete UTF-8 prefix (1..3 bytes) -> emit one U+FFFD per Unicode §3.9.
        ensure_room(3);
        std::memcpy(dst + write_pos, "\xEF\xBF\xBD", 3);
        write_pos += 3;
    }
    out.resize(write_pos);
}

std::string Qwen4Tokenizer::decode(std::span<const int64_t> ids, bool skip_special_tokens) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    std::string out;
    decode_into(ids, out, skip_special_tokens);
    return out;
}

Qwen4Tokenizer::DecodeStream Qwen4Tokenizer::make_decode_stream(bool skip_special_tokens) const {
    return DecodeStream(*this, skip_special_tokens);
}

std::string Qwen4Tokenizer::format_chat_messages(std::span<const ChatMessage> messages,
                                                 bool add_generation_prompt) const {
    ChatFormatOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    return format_chat_messages(messages, opts);
}

std::string Qwen4Tokenizer::format_chat_messages(std::span<const ChatMessage> messages,
                                                 const ChatFormatOptions& options) const {
    size_t est_bytes = 256 + messages.size() * 64;
    std::vector<std::string_view> tool_views;
    tool_views.reserve(options.tools_json.size());
    for (const auto& t : options.tools_json) {
        est_bytes += t.size() + 2;
        tool_views.push_back(t);
    }
    for (const auto& m : messages) {
        est_bytes += m.content.size() + m.reasoning_content.size();
        for (const auto& tc : m.tool_calls) est_bytes += tc.name.size() + tc.arguments.size() + 64;
    }
    std::string out;
    out.reserve(est_bytes);

    auto append_text = [&](std::string_view s) {
        out.append(s);
    };
    visit_qwen4_chat_template(messages, tool_views, options, append_text, append_text);
    return out;
}

void Qwen4Tokenizer::encode_chat_messages_into(std::span<const ChatMessage> messages,
                                               std::vector<int64_t>& out,
                                               const ChatFormatOptions& options) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    std::vector<std::string_view> tool_views;
    tool_views.reserve(options.tools_json.size());
    for (const auto& t : options.tools_json) tool_views.push_back(t);
    impl_->encode_chat_messages_impl(messages, tool_views, out, options);
}

void Qwen4Tokenizer::encode_chat_messages_into(std::span<const ChatMessage> messages,
                                               std::vector<int32_t>& out,
                                               const ChatFormatOptions& options) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    std::vector<std::string_view> tool_views;
    tool_views.reserve(options.tools_json.size());
    for (const auto& t : options.tools_json) tool_views.push_back(t);
    impl_->encode_chat_messages_impl(messages, tool_views, out, options);
}

void Qwen4Tokenizer::encode_chat_request_into(const ChatCompletionRequest& req,
                                              std::span<const ToolDefinition> active_tools,
                                              std::vector<int32_t>& out_ids,
                                              size_t max_vocab) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }
    out_ids.clear();

    ChatFormatOptions opts{};
    opts.add_generation_prompt = true;
    opts.reasoning_effort = req.reasoning_effort;
    opts.emit_reasoning_system_prompt = true;
    opts.enable_thinking = req.enable_thinking;
    opts.preserve_thinking = true;
    opts.wrap_tool_responses = false;
    opts.anti_injection = true;
    opts.strict_validation = false;
    opts.special_tool_example_tags = true;

    std::vector<std::string_view> tool_views;
    tool_views.reserve(active_tools.size());
    for (const auto& t : active_tools) {
        tool_views.push_back(t.raw_json);
    }

    impl_->encode_chat_messages_impl(req.messages, tool_views, out_ids, opts);

    const size_t vocab_limit = (max_vocab > 0) ? max_vocab : vocab_size();
    if (vocab_limit < vocab_size()) {
        size_t write = 0;
        for (size_t i = 0; i < out_ids.size(); ++i) {
            const int32_t id = out_ids[i];
            if (id >= 0 && static_cast<uint64_t>(id) < static_cast<uint64_t>(vocab_limit)) {
                out_ids[write++] = id;
            }
        }
        out_ids.resize(write);
    }
    if (out_ids.empty()) {
        out_ids.push_back(1);
    }
}

std::vector<int64_t> Qwen4Tokenizer::encode_chat_messages(
    std::span<const ChatMessage> messages,
    const ChatFormatOptions& options) const {
    std::vector<int64_t> out;
    encode_chat_messages_into(messages, out, options);
    return out;
}

namespace {

bool parse_tool_call_body_with_offset(std::string_view body,
                                      std::vector<ParsedToolCall>& out_calls,
                                      const ToolParseOptions& options,
                                      size_t id_offset) {
    const size_t initial_size = out_calls.size();
    const std::string_view trimmed = trim_ws(body);
    if (trimmed.empty()) return false;

    bool ok = false;
    if (trimmed.starts_with("<function=")) {
        ok = parse_qwen4_xml_tool_calls(body, options, out_calls);
    } else if (trimmed.front() == '{' || trimmed.front() == '[' || trimmed.starts_with("```")) {
        ok = parse_json_tool_calls(body, options, out_calls);
    } else {
        // Fallback: try XML then JSON in case of leading comments/newlines.
        ok = parse_qwen4_xml_tool_calls(body, options, out_calls) ||
             parse_json_tool_calls(body, options, out_calls);
    }

    if (!ok) {
        out_calls.resize(initial_size);
        return false;
    }
    for (size_t i = initial_size; i < out_calls.size(); ++i) {
        if (out_calls[i].id.empty()) {
            out_calls[i].id = "call_" + std::to_string(id_offset + i);
        }
    }
    return true;
}

ParsedAssistantOutput parse_assistant_output_with_offset(std::string_view text,
                                                         const ToolParseOptions& options,
                                                         size_t tool_call_id_offset) {
    ParsedAssistantOutput res;
    static constexpr std::string_view kImEnd = "<|im_end|>";
    static constexpr std::string_view kEos = "<|endoftext|>";
    static constexpr std::string_view kThinkOpen = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";
    static constexpr std::string_view kToolOpen = "<tool_call>";
    static constexpr std::string_view kToolClose = "</tool_call>";
    static constexpr std::string_view kRespOpen = "<tool_response>";
    static constexpr std::string_view kRespClose = "</tool_response>";

    // Truncate cleanly at the first stop token (<|im_end|> or <|endoftext|>).
    const size_t pos_im_end = text.find(kImEnd);
    const size_t pos_eos = text.find(kEos);
    const size_t stop_pos = std::min(pos_im_end, pos_eos);
    if (stop_pos != std::string_view::npos) {
        text = text.substr(0, stop_pos);
        res.stopped_at_eos = true;
    }

    bool in_thinking = options.initial_in_thinking;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        if (in_thinking) {
            const size_t close_pos = text.find(kThinkClose, pos);
            if (close_pos == std::string_view::npos) {
                res.reasoning_content.append(text.data() + pos, n - pos);
                res.has_unclosed_think = true;
                pos = n;
                break;
            }
            res.reasoning_content.append(text.data() + pos, close_pos - pos);
            pos = close_pos + kThinkClose.size();
            in_thinking = false;
            continue;
        }

        // Find the next control tag outside <think>.
        const size_t next_lt = text.find('<', pos);
        if (next_lt == std::string_view::npos) {
            res.content.append(text.data() + pos, n - pos);
            break;
        }
        if (next_lt > pos) {
            res.content.append(text.data() + pos, next_lt - pos);
            pos = next_lt;
        }

        const std::string_view rem = text.substr(pos);
        if (rem.starts_with(kThinkOpen)) {
            in_thinking = true;
            pos += kThinkOpen.size();
            continue;
        }
        if (rem.starts_with(kToolOpen)) {
            const size_t body_start = pos + kToolOpen.size();
            const size_t close_pos = find_matching_tool_call_close(text, body_start);
            if (close_pos == std::string_view::npos) {
                // Unclosed <tool_call> (typically truncated at max_tokens).
                ++res.unclosed_tool_calls;
                const std::string_view body = text.substr(body_start);
                if (options.recover_complete_unclosed_call &&
                    parse_tool_call_body_with_offset(
                        body, res.tool_calls, options, tool_call_id_offset)) {
                    pos = n;
                    break;
                }
                ++res.malformed_tool_calls;
                res.content.append(text.data() + pos, n - pos);
                pos = n;
                break;
            }
            const std::string_view body = text.substr(body_start, close_pos - body_start);
            if (!parse_tool_call_body_with_offset(
                    body, res.tool_calls, options, tool_call_id_offset)) {
                ++res.malformed_tool_calls;
                res.content.append(text.data() + pos,
                                   (close_pos + kToolClose.size()) - pos);
            }
            pos = close_pos + kToolClose.size();
            continue;
        }
        if (rem.starts_with(kRespOpen)) {
            const size_t body_start = pos + kRespOpen.size();
            const size_t close_pos = text.find(kRespClose, body_start);
            if (close_pos == std::string_view::npos) {
                res.content.append(text.data() + pos, n - pos);
                pos = n;
                break;
            }
            res.tool_responses.emplace_back(text.substr(body_start, close_pos - body_start));
            pos = close_pos + kRespClose.size();
            continue;
        }

        // Literal '<' (e.g. C++ template, comparison operator, HTML).
        res.content.push_back('<');
        ++pos;
    }

    if (in_thinking && pos == n) {
        res.has_unclosed_think = true;
    }
    return res;
}

}  // namespace

bool Qwen4Tokenizer::is_valid_json_object(std::string_view json_str, size_t max_depth) noexcept {
    try {
        json::Value parsed;
        return json::parse(json_str, parsed, nullptr, clamp_json_depth(max_depth)) &&
               parsed.is_object();
    } catch (...) {
        return false;
    }
}

ExtractedJsonObject Qwen4Tokenizer::extract_json_object(std::string_view text,
                                                        size_t max_depth) {
    ExtractedJsonObject res;
    if (!json::is_valid_utf8(text)) {
        res.error = "input contains invalid UTF-8";
        return res;
    }

    std::string_view s = trim_ascii_ws(text);
    if (s.empty()) {
        res.error = "empty JSON input";
        return res;
    }

    // Strip optional single balanced markdown code fence (e.g. ```json ... ``` or ````json ... ````).
    if (s.starts_with("```")) {
        size_t open_ticks = 0;
        while (open_ticks < s.size() && s[open_ticks] == '`') {
            ++open_ticks;
        }
        const size_t nl = s.find('\n', open_ticks);
        if (nl == std::string_view::npos) {
            res.error = "unclosed markdown code fence";
            return res;
        }
        const std::string_view info = trim_ascii_ws(s.substr(open_ticks, nl - open_ticks));
        for (char ch : info) {
            const bool ok_info = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                                 (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' ||
                                 ch == '.' || ch == '+' || ch == '/';
            if (!ok_info) {
                res.error = "invalid markdown code fence info string";
                return res;
            }
        }
        std::string_view inner = trim_ascii_ws(s.substr(nl + 1));
        size_t close_ticks = 0;
        while (close_ticks < inner.size() && inner[inner.size() - 1 - close_ticks] == '`') {
            ++close_ticks;
        }
        if (close_ticks < open_ticks) {
            res.error = "unclosed markdown code fence";
            return res;
        }
        inner.remove_suffix(close_ticks);
        s = trim_ascii_ws(inner);
        if (s.empty()) {
            res.error = "empty JSON inside markdown code fence";
            return res;
        }
    }

    if (s.front() != '{') {
        res.error = "expected JSON object starting with '{'";
        return res;
    }

    json::Value parsed;
    std::string parse_err;
    if (!json::parse(s, parsed, &parse_err, clamp_json_depth(max_depth))) {
        res.error = parse_err.empty() ? "invalid RFC 8259 JSON" : std::move(parse_err);
        return res;
    }
    if (!parsed.is_object()) {
        res.error = "JSON root value is not an object";
        return res;
    }
    res.json = s;
    return res;
}

bool Qwen4Tokenizer::parse_tool_call_body(std::string_view body,
                                          std::vector<ParsedToolCall>& out_calls,
                                          const ToolParseOptions& options) {
    return parse_tool_call_body_with_offset(body, out_calls, options, 0);
}

ParsedAssistantOutput Qwen4Tokenizer::parse_assistant_output(std::string_view text,
                                                             const ToolParseOptions& options) {
    return parse_assistant_output_with_offset(text, options, 0);
}

ParsedAssistantOutput Qwen4Tokenizer::parse_assistant_tokens(
    std::span<const int64_t> ids,
    const ToolParseOptions& options) const {
    if (!impl_) {
        throw std::runtime_error("Qwen4Tokenizer is not loaded");
    }

    ParsedAssistantOutput res;
    const int64_t id_eos = eos_token_id();
    const int64_t id_im_end = im_end_id();
    const int64_t id_think_open = think_start_id();
    const int64_t id_think_close = think_end_id();
    const int64_t id_tool_open = tool_call_start_id();
    const int64_t id_tool_close = tool_call_end_id();
    const int64_t id_resp_open = tool_response_start_id();
    const int64_t id_resp_close = tool_response_end_id();

    DecodeStream stream = make_decode_stream(/*skip_special_tokens=*/false);
    bool in_thinking = options.initial_in_thinking;
    bool in_special_tool = false;
    bool in_special_resp = false;
    std::string plain_buf;
    std::string tool_buf;
    std::string resp_buf;
    std::string chunk;
    chunk.reserve(64);

    auto flush_plain_segment = [&]() {
        if (plain_buf.empty()) return;
        // Parse any raw-text <think>/<tool_call>/<tool_response> tags emitted as normal text tokens.
        // Pass res.tool_calls.size() as id_offset so synthesized IDs never collide while explicit
        // custom JSON IDs (including "call_*") are preserved verbatim.
        ToolParseOptions sub_opts = options;
        sub_opts.initial_in_thinking = false;
        ParsedAssistantOutput sub =
            parse_assistant_output_with_offset(plain_buf, sub_opts, res.tool_calls.size());
        res.content.append(sub.content);
        res.reasoning_content.append(sub.reasoning_content);
        for (auto& tc : sub.tool_calls) {
            res.tool_calls.push_back(std::move(tc));
        }
        for (auto& tr : sub.tool_responses) {
            res.tool_responses.push_back(std::move(tr));
        }
        res.malformed_tool_calls += sub.malformed_tool_calls;
        res.unclosed_tool_calls += sub.unclosed_tool_calls;
        if (sub.has_unclosed_think) res.has_unclosed_think = true;
        if (sub.stopped_at_eos) res.stopped_at_eos = true;
        plain_buf.clear();
    };

    auto flush_utf8_to_active = [&]() {
        chunk.clear();
        stream.flush_into(chunk);
        if (chunk.empty()) return;
        if (in_thinking) {
            res.reasoning_content.append(chunk);
        } else if (in_special_tool) {
            tool_buf.append(chunk);
        } else if (in_special_resp) {
            resp_buf.append(chunk);
        } else {
            plain_buf.append(chunk);
        }
    };

    auto finalize_special_tool = [&](bool has_close_tag) {
        if (!has_close_tag) {
            ++res.unclosed_tool_calls;
        }
        const bool can_parse = has_close_tag || options.recover_complete_unclosed_call;
        if (can_parse && parse_tool_call_body(tool_buf, res.tool_calls, options)) {
            tool_buf.clear();
            return;
        }
        ++res.malformed_tool_calls;
        flush_plain_segment();
        res.content.append("<tool_call>");
        res.content.append(tool_buf);
        if (has_close_tag) {
            res.content.append("</tool_call>");
        }
        tool_buf.clear();
    };

    for (int64_t id : ids) {
        if (id == id_eos || id == id_im_end) {
            flush_utf8_to_active();
            res.stopped_at_eos = true;
            break;
        }
        if (id_think_open >= 0 && id == id_think_open && !in_thinking &&
            !in_special_tool && !in_special_resp) {
            flush_utf8_to_active();
            flush_plain_segment();
            in_thinking = true;
            continue;
        }
        if (id_think_close >= 0 && id == id_think_close && in_thinking) {
            flush_utf8_to_active();
            in_thinking = false;
            continue;
        }
        if (id_tool_open >= 0 && id == id_tool_open && !in_thinking && !in_special_resp) {
            flush_utf8_to_active();
            if (in_special_tool) {
                // Finalize prior unclosed <tool_call> before opening a nested special <tool_call>.
                finalize_special_tool(/*has_close_tag=*/false);
            } else {
                flush_plain_segment();
                in_special_tool = true;
            }
            tool_buf.clear();
            continue;
        }
        if (id_tool_close >= 0 && id == id_tool_close && in_special_tool) {
            flush_utf8_to_active();
            in_special_tool = false;
            finalize_special_tool(/*has_close_tag=*/true);
            continue;
        }
        if (id_resp_open >= 0 && id == id_resp_open && !in_thinking &&
            !in_special_tool && !in_special_resp) {
            flush_utf8_to_active();
            flush_plain_segment();
            in_special_resp = true;
            resp_buf.clear();
            continue;
        }
        if (id_resp_close >= 0 && id == id_resp_close && in_special_resp) {
            flush_utf8_to_active();
            in_special_resp = false;
            res.tool_responses.push_back(std::move(resp_buf));
            resp_buf.clear();
            continue;
        }

        chunk.clear();
        stream.step_into(id, chunk);
        if (chunk.empty()) continue;
        if (in_thinking) {
            res.reasoning_content.append(chunk);
        } else if (in_special_tool) {
            tool_buf.append(chunk);
        } else if (in_special_resp) {
            resp_buf.append(chunk);
        } else {
            plain_buf.append(chunk);
        }
    }

    flush_utf8_to_active();
    if (in_thinking) {
        res.has_unclosed_think = true;
    }
    if (in_special_tool) {
        in_special_tool = false;
        finalize_special_tool(/*has_close_tag=*/false);
    }
    if (in_special_resp) {
        in_special_resp = false;
        flush_plain_segment();
        res.content.append("<tool_response>");
        res.content.append(resp_buf);
        resp_buf.clear();
    }
    flush_plain_segment();
    return res;
}

PretokenizerKind Qwen4Tokenizer::pretokenizer_kind() const noexcept {
    return impl_ ? impl_->pretokenizer_kind : PretokenizerKind::Qwen4;
}

size_t Qwen4Tokenizer::vocab_size() const noexcept {
    return impl_ ? impl_->total_vocab_size : 0;
}

size_t Qwen4Tokenizer::base_vocab_size() const noexcept {
    return impl_ ? impl_->base_vocab_size : 0;
}

size_t Qwen4Tokenizer::num_merges() const noexcept {
    return impl_ ? impl_->num_merges : 0;
}

size_t Qwen4Tokenizer::num_added_tokens() const noexcept {
    return impl_ ? impl_->added_tokens.size() : 0;
}

int64_t Qwen4Tokenizer::bos_token_id() const noexcept {
    return impl_ ? impl_->bos_id : -1;
}

int64_t Qwen4Tokenizer::eos_token_id() const noexcept {
    return impl_ ? impl_->eos_id : kDefaultEosTokenId;
}

int64_t Qwen4Tokenizer::im_start_id() const noexcept {
    return impl_ ? impl_->im_start_id : kDefaultImStartTokenId;
}

int64_t Qwen4Tokenizer::im_end_id() const noexcept {
    return impl_ ? impl_->im_end_id : kDefaultImEndTokenId;
}

int64_t Qwen4Tokenizer::think_start_id() const noexcept {
    return impl_ ? impl_->think_start_id : -1;
}

int64_t Qwen4Tokenizer::think_end_id() const noexcept {
    return impl_ ? impl_->think_end_id : -1;
}

int64_t Qwen4Tokenizer::tool_call_start_id() const noexcept {
    return impl_ ? impl_->tool_call_start_id : -1;
}

int64_t Qwen4Tokenizer::tool_call_end_id() const noexcept {
    return impl_ ? impl_->tool_call_end_id : -1;
}

int64_t Qwen4Tokenizer::tool_response_start_id() const noexcept {
    return impl_ ? impl_->tool_response_start_id : -1;
}

int64_t Qwen4Tokenizer::tool_response_end_id() const noexcept {
    return impl_ ? impl_->tool_response_end_id : -1;
}

bool Qwen4Tokenizer::is_special_token(int64_t id) const noexcept {
    if (!impl_ || id < 0 || static_cast<size_t>(id) >= impl_->id_table.size()) {
        return false;
    }
    return (impl_->id_table[static_cast<size_t>(id)].flags() & Impl::TF_SPECIAL) != 0;
}

bool Qwen4Tokenizer::is_eos_token(int64_t id) const noexcept {
    if (id < 0) return false;
    if (id == eos_token_id()) return true;
    const int64_t im_end = im_end_id();
    if (im_end >= 0 && id == im_end) return true;
    if (impl_ && impl_->eot_id >= 0 && id == impl_->eot_id) return true;
    return false;
}

int64_t Qwen4Tokenizer::added_token_id(std::string_view token) const noexcept {
    if (!impl_ || token.empty()) return -1;
    uint32_t node = impl_->special_trie_root_child[static_cast<uint8_t>(token[0])];
    if (node == 0u) return -1;
    for (size_t k = 1; k < token.size(); ++k) {
        const auto& nd = impl_->special_trie_nodes[node];
        if (nd.edge_count == 0u) return -1;
        node = impl_->find_trie_child(nd, static_cast<uint8_t>(token[k]));
        if (node == 0u) return -1;
    }
    return impl_->special_trie_nodes[node].token_id;
}

std::vector<std::string_view> Qwen4Tokenizer::pretokenize(std::string_view text) {
    return pretokenize(text, PretokenizerKind::Qwen4);
}

std::vector<std::string_view> Qwen4Tokenizer::pretokenize(std::string_view text,
                                                          PretokenizerKind kind) {
    std::vector<std::string_view> pieces;
    if (kind == PretokenizerKind::Hy41) {
        pretokenize_hy41_callback(text, [&](std::string_view piece) { pieces.push_back(piece); });
    } else if (kind == PretokenizerKind::O200k) {
        pretokenize_o200k_callback(text, [&](std::string_view piece) { pieces.push_back(piece); });
    } else {
        pretokenize_callback(text, [&](std::string_view piece) { pieces.push_back(piece); });
    }
    return pieces;
}

// ============================================================================
// Qwen4Tokenizer::DecodeStream
// ============================================================================

Qwen4Tokenizer::DecodeStream::DecodeStream(const Qwen4Tokenizer& tokenizer,
                                           bool skip_special_tokens)
    : impl_(tokenizer.impl_), skip_special_tokens_(skip_special_tokens) {
    pending_bytes_.reserve(16);
}

Qwen4Tokenizer::DecodeStream::~DecodeStream() = default;
Qwen4Tokenizer::DecodeStream::DecodeStream(const DecodeStream&) = default;
Qwen4Tokenizer::DecodeStream& Qwen4Tokenizer::DecodeStream::operator=(const DecodeStream&) = default;
Qwen4Tokenizer::DecodeStream::DecodeStream(DecodeStream&&) noexcept = default;
Qwen4Tokenizer::DecodeStream& Qwen4Tokenizer::DecodeStream::operator=(DecodeStream&&) noexcept = default;

template <bool Borrow>
std::string_view Qwen4Tokenizer::DecodeStream::decode_step(int64_t id, std::string& out) {
    if (!impl_) return {};
    const Qwen4Tokenizer::Impl& im = *impl_;
    if (static_cast<uint64_t>(id) >= static_cast<uint64_t>(im.id_table.size())) {
        return {};
    }
    const Impl::TokenEntry e = im.id_table[static_cast<size_t>(id)];
    const uint8_t flags = e.flags();
    if ((flags & Impl::TF_VALID) == 0) return {};
    if (skip_special_tokens_ && (flags & Impl::TF_SPECIAL) != 0) return {};
    const char* tok_ptr = im.raw_arena.data() + e.offset;
    const uint32_t tok_len = e.length();
    // Ultra-fast path: when no incomplete UTF-8 bytes are pending and the token
    // itself is self-contained valid UTF-8 (true for >99% of Qwen4 tokens),
    // bypass pending_bytes_ and the UTF-8 validator entirely.
    if (pending_bytes_.empty() && (flags & Impl::TF_VALID_UTF8) != 0) {
        if constexpr (Borrow) return {tok_ptr, tok_len};
        out.append(tok_ptr, tok_len);
        return {};
    }
    if constexpr (Borrow) out.clear();
    pending_bytes_.append(tok_ptr, tok_len);
    const size_t consumed = flush_valid_utf8(pending_bytes_, out);
    if (consumed == pending_bytes_.size()) {
        pending_bytes_.clear();
    } else if (consumed > 0) {
        pending_bytes_.erase(0, consumed);
    }
    if constexpr (Borrow) return out;
    return {};
}

void Qwen4Tokenizer::DecodeStream::step_into(int64_t id, std::string& out) {
    decode_step<false>(id, out);
}

std::string_view Qwen4Tokenizer::DecodeStream::step_view(int64_t id, std::string& scratch) {
    return decode_step<true>(id, scratch);
}

std::string Qwen4Tokenizer::DecodeStream::step(int64_t id) {
    std::string out;
    step_into(id, out);
    return out;
}

void Qwen4Tokenizer::DecodeStream::flush_into(std::string& out) {
    if (pending_bytes_.empty()) return;
    const size_t consumed = flush_valid_utf8(pending_bytes_, out);
    if (consumed < pending_bytes_.size()) {
        // Remaining bytes are guaranteed to be a single valid incomplete UTF-8 prefix
        // (1..3 bytes) -> emit exactly one U+FFFD per Unicode §3.9 Substitution of Maximal Subparts.
        out.append("\xEF\xBF\xBD", 3);
    }
    pending_bytes_.clear();
}

std::string Qwen4Tokenizer::DecodeStream::flush() {
    std::string out;
    flush_into(out);
    return out;
}

void Qwen4Tokenizer::DecodeStream::reset() noexcept {
    pending_bytes_.clear();
}

}  // namespace q4::engine
