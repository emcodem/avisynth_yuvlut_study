// AviSynth+ filter: YuvLut(clip, string cube, string matrix_out, string "matrix_in", string "siting", int "bits", int "ny", int "nc", int "threads", bool "precise", int "limit", float "exact")
#include <avisynth.h>
#include "yuvlut_core.h"
#include <memory>
#include <string>
#include <algorithm>
#include <cctype>

class YuvLut : public GenericVideoFilter {
  yl::Model m; int siting, bitsIn, bitsOut, threads, outProp, limit; bool precise;
public:
  YuvLut(PClip c, const char* cube, const char* mout, const char* min, const char* sit, int bits, int ny, int nc, int thr, bool prec, int lim, double exact, IScriptEnvironment* env)
      : GenericVideoFilter(c), threads(thr), limit(lim), precise(prec) {
    if (limit < 0 || limit > 2) env->ThrowError("YuvLut: limit must be 0 (off), 1 (chroma legal at its position) or 2 (every pixel legal)");
    if (!(exact >= 0)) env->ThrowError("YuvLut: exact must be 0 (off) or the allowed error in 10 bit codes, for example 4");
    const bool c422 = vi.Is422() && vi.IsPlanar();
    if (!(vi.Is420() || c422) || vi.BitsPerComponent() > 16) env->ThrowError("YuvLut: input must be planar 4:2:0 or 4:2:2, 8 to 16 bit");
    if (vi.width & 1 || (!c422 && vi.height & 1)) env->ThrowError("YuvLut: width and height must be even");
    if (!(env->GetCPUFlags() & CPUF_AVX2) || !(env->GetCPUFlags() & CPUF_FMA3)) env->ThrowError("YuvLut: needs a CPU with AVX2 and FMA3");
    if (!*cube) env->ThrowError("YuvLut: cube file missing");
    bitsIn = vi.BitsPerComponent(); bitsOut = bits ? bits : bitsIn;
    const int types[17] = {0,0,0,0,0,0,0,0, VideoInfo::CS_YV12, 0, VideoInfo::CS_YUV420P10, 0, VideoInfo::CS_YUV420P12, 0, VideoInfo::CS_YUV420P14, 0, VideoInfo::CS_YUV420P16};
    const int types422[17] = {0,0,0,0,0,0,0,0, VideoInfo::CS_YV16, 0, VideoInfo::CS_YUV422P10, 0, VideoInfo::CS_YUV422P12, 0, VideoInfo::CS_YUV422P14, 0, VideoInfo::CS_YUV422P16};
    if (bitsOut < 8 || bitsOut > 16 || !types[bitsOut]) env->ThrowError("YuvLut: bits must be 8, 10, 12, 14 or 16");
    if (ny < 3 || ny > 64 || nc < 5 || nc > 64 || (size_t)(ny - 1) * (nc - 1) * (nc - 1) > 65535) env->ThrowError("YuvLut: grid too large ((ny-1)*(nc-1)^2 must stay below 65536)");
    int64_t pm = -1, pl = -1, pr = -1;
    if (env->FunctionExists("propGetInt")) {
      PVideoFrame f = child->GetFrame(0, env); const AVSMap* p = env->getFramePropsRO(f); int e = 0; int64_t v;
      v = env->propGetInt(p, "_Matrix", 0, &e); if (!e) pm = v;
      v = env->propGetInt(p, "_ChromaLocation", 0, &e); if (!e) pl = v;
      v = env->propGetInt(p, "_ColorRange", 0, &e); if (!e) pr = v;
    }
    if (pr == 0) env->ThrowError("YuvLut: input is tagged full range; only limited range YUV is supported");
    std::string mi = min; if (mi.empty()) mi = pm == 1 ? "709" : pm == 9 ? "2020" : (pm == 5 || pm == 6) ? "601" : "";
    if (mi.empty()) env->ThrowError("YuvLut: no usable _Matrix frame property, set matrix_in (\"709\", \"2020\" or \"601\")");
    yl::Matrix a, b;
    if (!yl::matrixFromName(mi, a)) env->ThrowError("YuvLut: matrix_in must be \"709\", \"2020\" or \"601\"");
    if (!yl::matrixFromName(mout, b)) env->ThrowError("YuvLut: matrix_out must be \"709\", \"2020\" or \"601\"");
    outProp = std::string(mout) == "709" ? 1 : std::string(mout) == "2020" ? 9 : 6;
    std::string s = sit; if (s.empty()) s = pl == 2 ? "topleft" : "left";
    if (s != "left" && s != "topleft") env->ThrowError("YuvLut: siting must be \"left\" or \"topleft\"");
    siting = c422 ? yl::C422 : s == "topleft" ? yl::TOPLEFT : yl::LEFT;   // 4:2:2 has one row of chroma per row of luma, only "left" makes sense
    if (c422 && !std::string(sit).empty() && s != "left") env->ThrowError("YuvLut: 4:2:2 is always sited left");
    yl::Cube q; std::string err; if (!yl::loadCube(cube, q, err)) env->ThrowError("YuvLut: %s", env->SaveString(err.c_str()));
    yl::FitParams P; P.nyL = P.nyC = ny; P.ncL = P.ncC = nc; P.bits = bitsIn; yl::fit(q, a, b, P, m);
    if (exact > 0) yl::markExact(m, q, a, (float)exact);
    if (!m.fast.ok) precise = true;
    vi.pixel_type = c422 ? types422[bitsOut] : types[bitsOut];
  }
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame s = child->GetFrame(n, env), d = env->NewVideoFrameP(vi, &s);
    const int pl[3] = {PLANAR_Y, PLANAR_U, PLANAR_V}; yl::Planes p; p.w = vi.width; p.h = vi.height; p.bits = bitsIn; p.bitsOut = bitsOut;
    for (int i = 0; i < 3; i++) { p.src[i] = s->GetReadPtr(pl[i]); p.srcPitch[i] = s->GetPitch(pl[i]); p.dst[i] = d->GetWritePtr(pl[i]); p.dstPitch[i] = d->GetPitch(pl[i]); }
    const int band = threads == 1 ? p.h : 64;
    auto run = [&](auto f) { yl::parallelFor((p.h + band - 1) / band, threads, [&](int j) { int a = j * band; f(a, std::min(p.h, a + band)); }); };
    run([&](int a, int b) { precise ? yl::processFrame(m, p, siting, 1, a, b) : yl::processFast(m, p, siting, a, b); });
    if (limit) {
      run([&](int a, int b) { yl::limitChroma(m.out, p, siting, limit == 2, a, b); });
      run([&](int a, int b) { yl::limitLuma(m.out, p, siting, limit == 2, a, b); });
    }
    if (env->FunctionExists("propSetInt")) {   // the LUT changes transfer and primaries in a way only the user knows
      AVSMap* o = env->getFramePropsRW(d); env->propSetInt(o, "_Matrix", outProp, 0);
      env->propDeleteKey(o, "_Transfer"); env->propDeleteKey(o, "_Primaries");
    }
    return d;
  }
  int __stdcall SetCacheHints(int h, int) override { return h == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }
};
static AVSValue __cdecl Create(AVSValue a, void*, IScriptEnvironment* env) {
  return new YuvLut(a[0].AsClip(), a[1].AsString(""), a[2].AsString(""), a[3].AsString(""), a[4].AsString(""), a[5].AsInt(0), a[6].AsInt(17), a[7].AsInt(49), a[8].AsInt(1), a[9].AsBool(false), a[10].AsInt(0), a[11].AsFloat(0), env);
}
const AVS_Linkage* AVS_linkage = nullptr;
extern "C" __declspec(dllexport) const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const v) {
  AVS_linkage = v;
  env->AddFunction("YuvLut", "c[cube]s[matrix_out]s[matrix_in]s[siting]s[bits]i[ny]i[nc]i[threads]i[precise]b[limit]i[exact]f", Create, nullptr);
  return "YuvLut: 3D LUTs applied directly to 4:2:0 and 4:2:2";
}
