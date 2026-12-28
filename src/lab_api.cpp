// C API used by the measurement scripts (tools/*.py).
#include "yuvlut_core.h"
#include <chrono>
#include <cstring>
#include <algorithm>
using namespace yl;
#define API extern "C" __declspec(dllexport)
struct Lut { Cube c; Matrix in, out; };
API void* lab_lut(const char* path, const char* mi, const char* mo, int resample) {
  auto* l = new Lut; std::string e;
  if (!loadCube(path, l->c, e) || !matrixFromName(mi, l->in) || !matrixFromName(mo, l->out)) { fprintf(stderr, "%s\n", e.c_str()); delete l; return nullptr; }
  if (resample > 0) l->c = resampleCube(l->c, resample);
  return l;
}
API void lab_ref444(void* h, const float* yuv, float* out, int n) {
  auto* l = (Lut*)h; parallelFor(256, 0, [&](int j) { for (size_t i = (size_t)n * j / 256; i < (size_t)n * (j + 1) / 256; i++) evalReference(l->c, l->in, l->out, yuv + 3 * i, out + 3 * i); });
}
API void* lab_fit(void* h, int nyL, int ncL, int nyC, int ncC, int flags, int bits, int samples, float adapt, float oogW, float oogF) {
  auto* l = (Lut*)h; FitParams p; p.nyL = nyL; p.ncL = ncL; p.nyC = nyC; p.ncC = ncC; p.flags = flags; p.bits = bits; p.adapt = adapt; p.oogWeight = oogW; p.oogFalloff = oogF; if (samples > 0) p.samples = samples;
  auto* m = new Model; fit(l->c, l->in, l->out, p, *m); return m;
}
API void lab_free_model(void* m) { delete (Model*)m; }
API double lab_fit_seconds(void* m) { return ((Model*)m)->fitSeconds; }
API double lab_bytes(void* m) { return (double)((Model*)m)->bytes(); }
// fine codes in, normalised yuv out (planar)
API void lab_eval444(void* h, int rgb, const uint16_t* y, const uint16_t* u, const uint16_t* v, float* oy, float* ou, float* ov, int n) {
  const int B = 4096; int nb = (n + B - 1) / B;
  RgbPath r; if (rgb) { auto* l = (Lut*)h; r.cube = l->c; r.in = l->in; r.out = l->out; }
  parallelFor(nb, 0, [&](int j) {
    uint16_t a[3][B + 16] = {}; float o[3][B + 16]; int s = j * B, k = std::min(B, n - s);
    memcpy(a[0], y + s, k * 2); memcpy(a[1], u + s, k * 2); memcpy(a[2], v + s, k * 2);
    if (rgb) rgbRow(r, a[0], a[1], a[2], o[0], o[1], o[2], k);
    else { lumaRow(*(Model*)h, a[0], a[1], a[2], o[0], k); chromaRow(*(Model*)h, a[0], a[1], a[2], o[1], o[2], k); }
    memcpy(oy + s, o[0], k * 4); memcpy(ou + s, o[1], k * 4); memcpy(ov + s, o[2], k * 4);
  });
}
// returns best seconds per frame over `reps`
API double lab_420(void* h, int rgb, int siting, int taps, const uint8_t* src, uint8_t* dst, int w, int hgt, int bits, int bitsOut, int threads, int reps) {
  RgbPath r; if (rgb) { auto* l = (Lut*)h; r.cube = l->c; r.in = l->in; r.out = l->out; r.bits = bits; r.fineBits = std::min(16, bits + 3); }
  int bi = bits > 8 ? 2 : 1, bo = bitsOut > 8 ? 2 : 1; Planes p; p.w = w; p.h = hgt; p.bits = bits; p.bitsOut = bitsOut;
  size_t n = (size_t)w * hgt; size_t c = siting == C422 ? n / 2 : n / 4; size_t o[3] = {0, n, n + c};
  for (int i = 0; i < 3; i++) { p.src[i] = src + o[i] * bi; p.dst[i] = dst + o[i] * bo; p.srcPitch[i] = (i ? w / 2 : w) * bi; p.dstPitch[i] = (i ? w / 2 : w) * bo; }
  const int band = 32; int nb = (hgt + band - 1) / band; double best = 1e9;
  for (int q = 0; q < reps; q++) {
    auto t0 = std::chrono::steady_clock::now();
    parallelFor(nb, threads, [&](int j) { int a = j * band, b = std::min(hgt, a + band); rgb ? processRgb(r, p, siting, a, b) : taps == 0 ? processFast(*(Model*)h, p, siting, a, b) : processFrame(*(Model*)h, p, siting, taps, a, b); });
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}
API int lab_fast_ok(void* m) { return ((Model*)m)->fast.ok; }
