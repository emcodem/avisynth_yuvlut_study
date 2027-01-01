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
// like lab_fit with one grid size for luma and chroma, plus the penalty for illegal results
API void* lab_fit_legal(void* h, int ny, int nc, int flags, int bits, float weight, int iters) {
  auto* l = (Lut*)h; FitParams p; p.nyL = p.nyC = ny; p.ncL = p.ncC = nc; p.flags = flags; p.bits = bits; p.legalWeight = weight; p.legalIters = iters;
  auto* m = new Model; fit(l->c, l->in, l->out, p, *m); return m;
}
// marks cells that are more than tol codes off; returns seconds, share[0..1] = marked luma / chroma cells
API double lab_exact(void* m, void* h, float tol, double* share) {
  auto* l = (Lut*)h; auto* M = (Model*)m; auto t0 = std::chrono::steady_clock::now(); markExact(*M, l->c, l->in, tol);
  for (int i = 0; i < 2; i++) { auto& b = (i ? M->C : M->L).bad; share[i] = (double)std::count(b.begin(), b.end(), 1) / b.size(); }
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
// share of these colours (fine codes) that lie in marked luma / chroma cells
API void lab_hits(void* m, const uint16_t* y, const uint16_t* u, const uint16_t* v, int n, double* share) {
  auto* M = (Model*)m; for (int c = 0; c < 2; c++) { auto& g = c ? M->C : M->L; size_t k = 0; auto f = [](float p, int q) { return std::min((int)p, q - 2); };
    for (int i = 0; i < n; i++) k += g.bad[((size_t)f(g.py[y[i]], g.ny) * (g.nc - 1) + f(g.pu[u[i]], g.nc)) * (g.nc - 1) + f(g.pv[v[i]], g.nc)]; share[c] = (double)k / n; }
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
// limit: 0 = off, 1 = chroma legal at its position, 2 = every pixel legal, 3 = the same with the chroma clipped in RGB
API double lab_420_limit(void* h, int rgb, int siting, int taps, const uint8_t* src, uint8_t* dst, int w, int hgt, int bits, int bitsOut, int threads, int reps, int limit) {
  RgbPath r; if (rgb) { auto* l = (Lut*)h; r.cube = l->c; r.in = l->in; r.out = l->out; r.bits = bits; r.fineBits = std::min(16, bits + 3); }
  int bi = bits > 8 ? 2 : 1, bo = bitsOut > 8 ? 2 : 1; Planes p; p.w = w; p.h = hgt; p.bits = bits; p.bitsOut = bitsOut;
  size_t n = (size_t)w * hgt; size_t c = siting == C422 ? n / 2 : n / 4; size_t o[3] = {0, n, n + c};
  for (int i = 0; i < 3; i++) { p.src[i] = src + o[i] * bi; p.dst[i] = dst + o[i] * bo; p.srcPitch[i] = (i ? w / 2 : w) * bi; p.dstPitch[i] = (i ? w / 2 : w) * bo; }
  const int band = 32; int nb = (hgt + band - 1) / band; double best = 1e9;
  for (int q = 0; q < reps; q++) {
    auto t0 = std::chrono::steady_clock::now();
    parallelFor(nb, threads, [&](int j) { int a = j * band, b = std::min(hgt, a + band); rgb ? processRgb(r, p, siting, a, b) : taps == 0 ? processFast(*(Model*)h, p, siting, a, b) : processFrame(*(Model*)h, p, siting, taps, a, b); });
    if (limit) {
      const Matrix mo = rgb ? r.out : ((Model*)h)->out;
      parallelFor(nb, threads, [&](int j) { limitChroma(mo, p, siting, limit == 3, j * band, std::min(hgt, j * band + band)); });
      parallelFor(nb, threads, [&](int j) { limitLuma(mo, p, siting, limit >= 2, j * band, std::min(hgt, j * band + band)); });
    }
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}
API double lab_420(void* h, int rgb, int siting, int taps, const uint8_t* src, uint8_t* dst, int w, int hgt, int bits, int bitsOut, int threads, int reps) {
  return lab_420_limit(h, rgb, siting, taps, src, dst, w, hgt, bits, bitsOut, threads, reps, 0);
}
// largest correction of the luma / chroma tables (1 = full range), and the shifts of the integer path
API void lab_ranges(void* m, double* r) { auto* M = (Model*)m; for (int i = 0; i < 2; i++) { float x = 0; for (float c : (i ? M->C : M->L).cells) x = std::max(x, std::fabs(c)); r[i] = x; } r[2] = M->fast.shL; r[3] = M->fast.shC; }
API int lab_fast_ok(void* m) { return ((Model*)m)->fast.ok; }
