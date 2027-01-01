#include "yuvlut_core.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <array>

namespace yl {

void parallelFor(int n, int threads, const std::function<void(int)>& f) {
  if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
  threads = std::min(threads, n);
  if (threads <= 1) { for (int i = 0; i < n; i++) f(i); return; }
  std::atomic<int> next{0};
  auto run = [&] { for (int i; (i = next++) < n;) f(i); };
  std::vector<std::thread> t;
  for (int i = 1; i < threads; i++) t.emplace_back(run);
  run();
  for (auto& x : t) x.join();
}

// ---------------------------------------------------------------- .cube
bool loadCube(const char* path, Cube& c, std::string& err) {
  FILE* f = fopen(path, "rb");
  if (!f) { err = std::string("cannot open ") + path; return false; }
  std::string s; char buf[65536]; size_t k;
  while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
  fclose(f);
  const char* p = s.c_str(); size_t got = 0;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (!*p) break;
    const char* e = p; while (*e && *e != '\n') e++;
    if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') {
      if (!c.n) { err = "data before LUT_3D_SIZE"; return false; }
      char* q = (char*)p; float x[3];
      for (int i = 0; i < 3; i++) { char* r; x[i] = strtof(q, &r); if (r == q || r > e) { err = "bad data line"; return false; } q = r; }
      if (got < (size_t)c.n * c.n * c.n) { for (int i = 0; i < 3; i++) c.v[got * 4 + i] = x[i]; }
      got++;
    } else if (!strncmp(p, "LUT_3D_SIZE", 11)) {
      c.n = atoi(p + 11);
      if (c.n < 2 || c.n > 256) { err = "bad LUT_3D_SIZE"; return false; }
      c.v.assign((size_t)c.n * c.n * c.n * 4, 0.f);
    } else if (!strncmp(p, "LUT_1D_SIZE", 11)) { err = "1D LUTs are not supported"; return false; }
    else if (!strncmp(p, "DOMAIN_MIN", 10)) sscanf(p + 10, "%f %f %f", c.dmin, c.dmin + 1, c.dmin + 2);
    else if (!strncmp(p, "DOMAIN_MAX", 10)) sscanf(p + 10, "%f %f %f", c.dmax, c.dmax + 1, c.dmax + 2);
    p = e;
  }
  if (!c.n || got != (size_t)c.n * c.n * c.n) { err = "wrong number of LUT entries"; return false; }
  return true;
}

static void tetra(const Cube& c, const float* rgb, float* o) {
  int n = c.n, i[3]; float f[3];
  for (int k = 0; k < 3; k++) {
    float x = (rgb[k] - c.dmin[k]) / (c.dmax[k] - c.dmin[k]);
    x = std::min(1.f, std::max(0.f, x)) * (n - 1);
    i[k] = std::min((int)x, n - 2); f[k] = x - i[k];
  }
  const int st[3] = {4, 4 * n, 4 * n * n};
  int a = 0, b = 1, d = 2;                       // sort fractions descending
  if (f[a] < f[b]) std::swap(a, b);
  if (f[b] < f[d]) std::swap(b, d);
  if (f[a] < f[b]) std::swap(a, b);
  const float* p0 = &c.v[(size_t)i[0] * st[0] + (size_t)i[1] * st[1] + (size_t)i[2] * st[2]];
  const float *p1 = p0 + st[a], *p2 = p1 + st[b], *p3 = p2 + st[d];
  for (int k = 0; k < 3; k++) o[k] = p0[k] * (1 - f[a]) + p1[k] * (f[a] - f[b]) + p2[k] * (f[b] - f[d]) + p3[k] * f[d];
}

Cube resampleCube(const Cube& c, int n) {
  Cube r; r.n = n; r.v.assign((size_t)n * n * n * 4, 0.f);
  for (int k = 0; k < 3; k++) r.dmin[k] = c.dmin[k], r.dmax[k] = c.dmax[k];
  for (int b = 0; b < n; b++) for (int g = 0; g < n; g++) for (int a = 0; a < n; a++) {
    int q[3] = {a, g, b}; float x[3];
    for (int k = 0; k < 3; k++) x[k] = c.dmin[k] + (c.dmax[k] - c.dmin[k]) * q[k] / (n - 1);
    tetra(c, x, &r.v[(size_t)4 * (a + (size_t)n * (g + (size_t)n * b))]);
  }
  return r;
}

bool matrixFromName(const std::string& s, Matrix& m) {
  if (s == "709") m = {0.2126f, 0.0722f};
  else if (s == "2020") m = {0.2627f, 0.0593f};
  else if (s == "601") m = {0.299f, 0.114f};
  else return false;
  return true;
}
static inline void toRgb(const Matrix& m, const float* p, float* o) {
  float kg = 1 - m.kr - m.kb;
  o[0] = p[0] + 2 * (1 - m.kr) * p[2];
  o[2] = p[0] + 2 * (1 - m.kb) * p[1];
  o[1] = (p[0] - m.kr * o[0] - m.kb * o[2]) / kg;
}
static inline void toYuv(const Matrix& m, const float* c, float* o) {
  float y = m.kr * c[0] + (1 - m.kr - m.kb) * c[1] + m.kb * c[2];
  o[0] = y; o[1] = (c[2] - y) / (2 * (1 - m.kb)); o[2] = (c[0] - y) / (2 * (1 - m.kr));
}
void evalReference(const Cube& c, const Matrix& in, const Matrix& out, const float* yuv, float* res) {
  float a[3], b[3]; toRgb(in, yuv, a); tetra(c, a, b); toYuv(out, b, res);
}

// ---------------------------------------------------------------- fitting
static inline float fineToY(int f, int fb) { return (f - 16.f * (1 << (fb - 8))) / (219.f * (1 << (fb - 8))); }
static inline float fineToC(int f, int fb) { return (f - 128.f * (1 << (fb - 8))) / (224.f * (1 << (fb - 8))); }

struct Rng { uint64_t s; float operator()() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float)((s >> 40) * (1.0 / 16777216.0)); } };

static const int DB = 256;                       // bins of the axis density
struct Axis { std::vector<float> pos; };         // fine -> grid position

// Turns a density (DB bins over the fine range) into positions; pin >= 0 puts a node exactly on that fine code.
static std::vector<float> buildAxis(const std::vector<double>& dens, int fineN, int nodes, int pin) {
  std::vector<double> cdf(fineN + 1, 0.0);
  for (int i = 0; i < fineN; i++) {
    double x = (i + 0.5) / fineN * DB - 0.5; int b = std::clamp((int)std::floor(x), 0, DB - 2);
    double t = std::clamp(x - b, 0.0, 1.0);
    cdf[i + 1] = cdf[i] + dens[b] * (1 - t) + dens[b + 1] * t;
  }
  std::vector<float> pos(fineN); double tot = cdf[fineN - 1]; int N = nodes - 1;
  if (pin < 0) { for (int i = 0; i < fineN; i++) pos[i] = (float)(cdf[i] / tot * N); }
  else {
    int k = std::clamp((int)std::lround(cdf[pin] / tot * N), 1, N - 1);
    for (int i = 0; i < fineN; i++)
      pos[i] = i <= pin ? (float)(cdf[i] / cdf[pin] * k) : (float)(k + (cdf[i] - cdf[pin]) / (tot - cdf[pin]) * (N - k));
  }
  return pos;
}

struct Sample { uint16_t f[3]; float w; float t[3]; };

// Weighted least squares for the node values of a trilinear grid (normal equations, 27-point stencil, Jacobi CG).
static void solveGrid(const std::vector<Sample>& S, const Grid& g, int ch0, int nch, std::vector<float>& nodes, int threads) {
  const int ny = g.ny, nc = g.nc, N = ny * nc * nc;
  const int T = std::min(threads, 16);
  std::vector<std::vector<float>> As(T), Bs(T);
  parallelFor(T, T, [&](int t) {
    auto& A = As[t]; auto& B = Bs[t]; A.assign((size_t)N * 27, 0.f); B.assign((size_t)N * nch, 0.f);
    size_t a = S.size() * t / T, b = S.size() * (t + 1) / T;
    for (size_t s = a; s < b; s++) {
      const Sample& q = S[s];
      float p[3] = {g.py[q.f[0]], g.pu[q.f[1]], g.pv[q.f[2]]}; int i[3]; float w[3][2];
      const int lim[3] = {ny - 2, nc - 2, nc - 2};
      for (int k = 0; k < 3; k++) { i[k] = std::min((int)p[k], lim[k]); w[k][1] = p[k] - i[k]; w[k][0] = 1 - w[k][1]; }
      for (int c = 0; c < 8; c++) {
        int cy = c >> 2, cu = (c >> 1) & 1, cv = c & 1; float wc = w[0][cy] * w[1][cu] * w[2][cv] * q.w;
        int n = ((i[0] + cy) * nc + i[1] + cu) * nc + i[2] + cv; float* row = &A[(size_t)n * 27];
        for (int d = 0; d < 8; d++) {
          int dy = d >> 2, du = (d >> 1) & 1, dv = d & 1;
          row[((dy - cy + 1) * 3 + du - cu + 1) * 3 + dv - cv + 1] += wc * w[0][dy] * w[1][du] * w[2][dv];
        }
        for (int k = 0; k < nch; k++) B[(size_t)n * nch + k] += wc * q.t[ch0 + k];
      }
    }
  });
  std::vector<double> A((size_t)N * 27), B((size_t)N * nch);
  parallelFor(64, threads, [&](int j) {
    size_t a = (size_t)N * j / 64, b = (size_t)N * (j + 1) / 64;
    for (int t = 0; t < T; t++) {
      for (size_t i = a * 27; i < b * 27; i++) A[i] += As[t][i];
      for (size_t i = a * nch; i < b * nch; i++) B[i] += Bs[t][i];
    }
  });
  int off[27]; for (int k = 0; k < 27; k++) off[k] = ((k / 9 - 1) * nc + (k / 3 % 3 - 1)) * nc + (k % 3 - 1);
  // weak smoothness pull along each axis so unseen nodes extend their neighbours instead of staying free
  double mean = 0; for (int n = 0; n < N; n++) mean += A[(size_t)n * 27 + 13]; mean /= N;
  const double lam = 1e-4 * mean; const int st[3] = {9, 3, 1};
  for (int y = 0; y < ny; y++) for (int u = 0; u < nc; u++) for (int v = 0; v < nc; v++) {
    int n = (y * nc + u) * nc + v, q[3] = {y, u, v}, lim[3] = {ny, nc, nc};
    for (int k = 0; k < 3; k++) for (int s = -1; s <= 1; s += 2)
      if (q[k] + s >= 0 && q[k] + s < lim[k]) { A[(size_t)n * 27 + 13] += lam; A[(size_t)n * 27 + 13 + s * st[k]] -= lam; }
    A[(size_t)n * 27 + 13] += lam * 1e-3;
  }
  nodes.assign((size_t)N * nch, 0.f);
  parallelFor(nch, nch, [&](int c) {
    std::vector<double> x(N, 0.0), r(N), z(N), p(N), q(N);
    double rz = 0, r0 = 0;
    for (int i = 0; i < N; i++) { r[i] = B[(size_t)i * nch + c]; z[i] = r[i] / A[(size_t)i * 27 + 13]; p[i] = z[i]; rz += r[i] * z[i]; }
    r0 = rz;
    for (int it = 0; it < 150 && rz > r0 * 1e-10 && rz > 0; it++) {
      double pq = 0;
      for (int i = 0; i < N; i++) {
        double s = 0; const double* a = &A[(size_t)i * 27];
        for (int k = 0; k < 27; k++) { int j = i + off[k]; if (j >= 0 && j < N) s += a[k] * p[j]; }
        q[i] = s; pq += s * p[i];
      }
      double al = rz / pq, n = 0;
      for (int i = 0; i < N; i++) { x[i] += al * p[i]; r[i] -= al * q[i]; z[i] = r[i] / A[(size_t)i * 27 + 13]; n += r[i] * z[i]; }
      double be = n / rz; rz = n;
      for (int i = 0; i < N; i++) p[i] = z[i] + be * p[i];
    }
    for (int i = 0; i < N; i++) nodes[(size_t)i * nch + c] = (float)x[i];
  });
}

static void packCells(Grid& g, const std::vector<float>& nodes, int nch) {
  int ny = g.ny, nc = g.nc;
  g.cells.assign((size_t)(ny - 1) * (nc - 1) * (nc - 1) * 8 * nch, 0.f);
  float* o = g.cells.data();
  for (int y = 0; y < ny - 1; y++) for (int u = 0; u < nc - 1; u++) for (int v = 0; v < nc - 1; v++)
    for (int k = 0; k < nch; k++) for (int c = 0; c < 8; c++)
      *o++ = nodes[(size_t)(((y + (c >> 2)) * nc + u + ((c >> 1) & 1)) * nc + v + (c & 1)) * nch + k];
}

void fit(const Cube& cube, const Matrix& in, const Matrix& out, const FitParams& P, Model& m) {
  auto t0 = std::chrono::steady_clock::now();
  const int threads = (int)std::thread::hardware_concurrency();
  m.out = out; m.bits = P.bits; m.fineBits = std::min(16, P.bits + 3);
  const int fb = m.fineBits, FN = 1 << fb, mid = FN / 2;
  auto F = [&](float y, float u, float v, float* o) { float p[3] = {y, u, v}; evalReference(cube, in, out, p, o); };

  // --- 1D part: exact on the neutral axis, first-order chroma response around it
  m.lum.assign((size_t)FN * 4, 0.f); m.chr.assign((size_t)FN * 8, 0.f);
  parallelFor(64, threads, [&](int j) {
    for (int f = FN / 64 * j; f < FN / 64 * (j + 1); f++) {
      float y = fineToY(f, fb), o[3]; F(y, 0, 0, o);
      float* L = &m.lum[(size_t)f * 4]; float* C = &m.chr[(size_t)f * 8];
      if (P.flags & F_CURVE) { L[0] = o[0]; C[0] = o[1]; C[4] = o[2]; }
      // least-squares slope over in-gamut chroma offsets
      double suu = 1e-9, svv = 1e-9, suv = 0, b[3][2] = {};
      for (int r = 1; r <= 3; r++) for (int a = 0; a < 12; a++) {
        float an = a * 0.5235988f, u = 0.04f * r * cosf(an), v = 0.04f * r * sinf(an), p[3] = {y, u, v}, c[3], q[3];
        toRgb(in, p, c); float over = 0; for (float x : c) over = std::max({over, -x, x - 1});
        double w = std::exp(-over * 40.0) / r; F(y, u, v, q);
        suu += w * u * u; svv += w * v * v; suv += w * u * v;
        for (int k = 0; k < 3; k++) { b[k][0] += w * u * (q[k] - o[k]); b[k][1] += w * v * (q[k] - o[k]); }
      }
      double det = suu * svv - suv * suv; float g[3][2];
      for (int k = 0; k < 3; k++) { g[k][0] = (float)((b[k][0] * svv - b[k][1] * suv) / det); g[k][1] = (float)((b[k][1] * suu - b[k][0] * suv) / det); }
      if (P.flags & F_LUMALIN) { L[1] = g[0][0]; L[2] = g[0][1]; }
      if (P.flags & F_CHROMAMAT) { C[1] = g[1][0]; C[2] = g[1][1]; C[5] = g[2][0]; C[6] = g[2][1]; }
    }
  });

  if (P.flags & F_CONSTMAT) {                     // one chroma matrix for all luma levels; the residual takes the rest
    double q[4] = {}, w = 0;
    for (int f = 0; f < FN; f++) { float y = fineToY(f, fb); if (y < 0.05f || y > 0.95f) continue; const float* C = &m.chr[(size_t)f * 8]; q[0] += C[1]; q[1] += C[2]; q[2] += C[5]; q[3] += C[6]; w++; }
    for (int f = 0; f < FN; f++) { float* C = &m.chr[(size_t)f * 8]; C[1] = (float)(q[0] / w); C[2] = (float)(q[1] / w); C[5] = (float)(q[2] / w); C[6] = (float)(q[3] / w); }
  }

  // --- samples: uniform RGB, near-neutral RGB, plus the whole YUV code cube with low weight
  auto residual = [&](const uint16_t* f, float* t) {
    float y = fineToY(f[0], fb), u = fineToC(f[1], fb), v = fineToC(f[2], fb); F(y, u, v, t);
    const float* L = &m.lum[(size_t)f[0] * 4]; const float* C = &m.chr[(size_t)f[0] * 8];
    t[0] -= L[0] + L[1] * u + L[2] * v; t[1] -= C[0] + C[1] * u + C[2] * v; t[2] -= C[4] + C[5] * u + C[6] * v;
  };
  std::vector<Sample> S(P.samples);
  const float ys = 219.f * (1 << (fb - 8)), cs = 224.f * (1 << (fb - 8)), yo = 16.f * (1 << (fb - 8));
  parallelFor(64, threads, [&](int j) {
    Rng R{0x9E3779B97F4A7C15ull * (j + 1)}; for (int k = 0; k < 8; k++) R();
    for (size_t i = S.size() * j / 64; i < S.size() * (j + 1) / 64; i++) {
      Sample& s = S[i]; float c[3], p[3]; int kind = i % 10;
      if (kind < 8) {
        for (float& x : c) x = R();
        if (kind >= 3) { float g = R(), k = R(); k *= k; for (float& x : c) x = g + (x - g) * k; }
        toYuv(in, c, p); s.w = 1;
        float q[3] = {p[0] * ys + yo, p[1] * cs + mid, p[2] * cs + mid};
        for (int k = 0; k < 3; k++) s.f[k] = (uint16_t)std::clamp((int)std::lround(q[k]), 0, FN - 1);
      } else {
        for (int k = 0; k < 3; k++) s.f[k] = (uint16_t)std::min((int)(R() * FN), FN - 1);
        p[0] = fineToY(s.f[0], fb); p[1] = fineToC(s.f[1], fb); p[2] = fineToC(s.f[2], fb); toRgb(in, p, c);
        float over = 0; for (float x : c) over = std::max({over, -x, x - 1});
        s.w = over <= 0 ? 1.f : std::max(0.01f, P.oogWeight * std::exp(-over * P.oogFalloff));
      }
      residual(s.f, s.t);
    }
  });

  // --- axis warps from the curvature of the residual
  std::vector<double> dl[3], dc[3];
  for (int a = 0; a < 3; a++) { dl[a].assign(DB, 1.0); dc[a].assign(DB, 1.0); }
  if (P.flags & F_WARP) {
    const int h = FN / 48; const int NT = 24;
    std::vector<std::array<std::array<std::vector<double>, 3>, 3>> acc(NT); // [chan group: L, C, weight][axis]
    parallelFor(NT, threads, [&](int t) {
      for (auto& g : acc[t]) for (auto& a : g) a.assign(DB, 0.0);
      for (size_t i = t; i < S.size() / 4; i += NT) {
        const Sample& s = S[i]; if (s.w < 1) continue;
        for (int a = 0; a < 3; a++) {
          if (s.f[a] < h || s.f[a] >= FN - h) continue;
          uint16_t q[3] = {s.f[0], s.f[1], s.f[2]}; float A[3], B[3];
          q[a] = (uint16_t)(s.f[a] - h); residual(q, A); q[a] = (uint16_t)(s.f[a] + h); residual(q, B);
          float d[3]; for (int k = 0; k < 3; k++) d[k] = A[k] + B[k] - 2 * s.t[k];
          int b = s.f[a] * DB / FN;
          acc[t][0][a][b] += d[0] * d[0]; acc[t][1][a][b] += d[1] * d[1] + d[2] * d[2]; acc[t][2][a][b] += 1;
        }
      }
    });
    for (int a = 0; a < 3; a++) for (int g = 0; g < 2; g++) {
      std::vector<double> e(DB), sm(DB); 
      for (int b = 0; b < DB; b++) { double x = 0, w = 200; for (auto& q : acc) x += q[g][a][b], w += q[2][a][b]; e[b] = std::pow(x / w, 0.2); }
      double avg = 0;
      for (int b = 0; b < DB; b++) { double x = 0, w = 0; for (int k = -6; k <= 6; k++) if (b + k >= 0 && b + k < DB) { double q = 7 - std::abs(k); x += q * e[b + k]; w += q; } sm[b] = x / w; avg += sm[b] / DB; }
      auto& D = g ? dc[a] : dl[a];
      for (int b = 0; b < DB; b++) D[b] = (1 - P.adapt) + P.adapt * (avg > 0 ? sm[b] / avg : 1);
    }
  }
  if (P.flags & F_SHARED) for (int a = 0; a < 3; a++) for (int b = 0; b < DB; b++) dl[a][b] = dc[a][b] = 0.5 * (dl[a][b] + dc[a][b]);
  auto build = [&](const std::vector<Sample>& S, Grid& g, int ny, int nc, std::vector<double>* d, int ch0, int nch, std::vector<float>& nodes) {
    g.ny = ny; g.nc = nc;
    g.py = buildAxis(d[0], FN, ny, -1); g.pu = buildAxis(d[1], FN, nc, mid); g.pv = buildAxis(d[2], FN, nc, mid);
    if (P.flags & F_LSQ) solveGrid(S, g, ch0, nch, nodes, threads);
    else {
      nodes.resize((size_t)ny * nc * nc * nch);
      auto inv = [&](const std::vector<float>& p, int k) { auto it = std::lower_bound(p.begin(), p.end(), (float)k - 1e-4f); return (uint16_t)std::min<size_t>(it - p.begin(), FN - 1); };
      for (int y = 0; y < ny; y++) for (int u = 0; u < nc; u++) for (int v = 0; v < nc; v++) {
        uint16_t f[3] = {inv(g.py, y), inv(g.pu, u), inv(g.pv, v)}; float t[3]; residual(f, t);
        for (int k = 0; k < nch; k++) nodes[(size_t)((y * nc + u) * nc + v) * nch + k] = t[ch0 + k];
      }
    }
    if (P.flags & F_CURVE) {   // neutral axis is exact by construction: its residual is zero
      int cu = (int)std::lround(g.pu[mid]), cv = (int)std::lround(g.pv[mid]);
      for (int y = 0; y < ny; y++) for (int k = 0; k < nch; k++) nodes[(size_t)((y * nc + cu) * nc + cv) * nch + k] = 0;
    }
    packCells(g, nodes, nch);
  };
  std::vector<float> nL, nC;
  build(S, m.L, P.nyL, P.ncL, dl, 0, 1, nL);
  build(S, m.C, P.nyC, P.ncC, dc, 1, 2, nC);
  if (P.flags & F_LEGALNODES) {                   // mixtures of legal colours are legal, so legal nodes are enough
    for (size_t i = 0; i < nL.size(); i++) {
      float p[3] = {nL[i], nC[2 * i], nC[2 * i + 1]}, c[3]; toRgb(out, p, c); for (float& x : c) x = std::clamp(x, 0.f, 1.f);
      toYuv(out, c, p); nL[i] = p[0]; nC[2 * i] = p[1]; nC[2 * i + 1] = p[2];
    }
    packCells(m.L, nL, 1); packCells(m.C, nC, 2);
  }
  // --- penalty for illegal results: samples that come out illegal get an extra target, their own result clipped to legal RGB
  for (int it = 0; it < (P.legalWeight > 0 ? P.legalIters : 0); it++) {
    std::vector<Sample> Q(S);
    parallelFor(256, threads, [&](int j) {
      const int B = 1024; uint16_t f[3][B + 16] = {}; float o[3][B + 16];
      for (size_t a = S.size() * j / 256, e = S.size() * (j + 1) / 256; a < e; a += B) {
        int n = (int)std::min<size_t>(B, e - a);
        for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) f[k][i] = S[a + i].f[k];
        lumaRow(m, f[0], f[1], f[2], o[0], n); chromaRow(m, f[0], f[1], f[2], o[1], o[2], n);
        for (int i = 0; i < n; i++) {
          float p[3] = {o[0][i], o[1][i], o[2][i]}, c[3], q[3], full[3]; toRgb(out, p, c);
          float over = 0; for (float& x : c) { over = std::max({over, -x, x - 1}); x = std::clamp(x, 0.f, 1.f); }
          if (over < 1e-4f) continue;
          Sample& s = Q[a + i]; toYuv(out, c, q);
          F(fineToY(s.f[0], fb), fineToC(s.f[1], fb), fineToC(s.f[2], fb), full);   // full - t = the 1D part
          for (int k = 0; k < 3; k++) s.t[k] = (s.t[k] + P.legalWeight * (q[k] - (full[k] - S[a + i].t[k]))) / (1 + P.legalWeight);
          s.w *= 1 + P.legalWeight;
        }
      }
    });
    build(Q, m.L, P.nyL, P.ncL, dl, 0, 1, nL);
    build(Q, m.C, P.nyC, P.ncC, dc, 1, 2, nC);
  }
  buildFast(m);
  m.fitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------- AVX2 kernels
static inline __m256i load8(const uint16_t* p) { return _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)); }
static inline void transpose8(__m256* r) {
  __m256 a[8], b[8];
  for (int i = 0; i < 4; i++) { a[2*i] = _mm256_unpacklo_ps(r[2*i], r[2*i+1]); a[2*i+1] = _mm256_unpackhi_ps(r[2*i], r[2*i+1]); }
  for (int i = 0; i < 2; i++) {
    b[4*i]   = _mm256_shuffle_ps(a[4*i],   a[4*i+2], 0x44); b[4*i+1] = _mm256_shuffle_ps(a[4*i],   a[4*i+2], 0xEE);
    b[4*i+2] = _mm256_shuffle_ps(a[4*i+1], a[4*i+3], 0x44); b[4*i+3] = _mm256_shuffle_ps(a[4*i+1], a[4*i+3], 0xEE);
  }
  for (int i = 0; i < 4; i++) { r[i] = _mm256_permute2f128_ps(b[i], b[i+4], 0x20); r[i+4] = _mm256_permute2f128_ps(b[i], b[i+4], 0x31); }
}
static inline __m256 lerp(__m256 a, __m256 b, __m256 t) { return _mm256_fmadd_ps(_mm256_sub_ps(b, a), t, a); }
// 8 pixels x 4 floats {a,b,c,-} from records of `rec` floats
static inline void loadRec4(const float* t, const uint32_t* ix, int rec, int off, __m256& a, __m256& b, __m256& c) {
  __m256 q[4];
  for (int i = 0; i < 4; i++) q[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(t + (size_t)ix[i] * rec + off)), _mm_loadu_ps(t + (size_t)ix[i+4] * rec + off), 1);
  __m256 l0 = _mm256_unpacklo_ps(q[0], q[1]), h0 = _mm256_unpackhi_ps(q[0], q[1]), l1 = _mm256_unpacklo_ps(q[2], q[3]), h1 = _mm256_unpackhi_ps(q[2], q[3]);
  a = _mm256_shuffle_ps(l0, l1, 0x44); b = _mm256_shuffle_ps(l0, l1, 0xEE); c = _mm256_shuffle_ps(h0, h1, 0x44);
}
struct CellPos { __m256 fy, fu, fv; alignas(32) uint32_t ix[8]; };
static inline void locate(const Grid& g, __m256i y, __m256i u, __m256i v, CellPos& c) {
  __m256 py = _mm256_i32gather_ps(g.py.data(), y, 4), pu = _mm256_i32gather_ps(g.pu.data(), u, 4), pv = _mm256_i32gather_ps(g.pv.data(), v, 4);
  __m256i iy = _mm256_min_epi32(_mm256_cvttps_epi32(py), _mm256_set1_epi32(g.ny - 2));
  __m256i iu = _mm256_min_epi32(_mm256_cvttps_epi32(pu), _mm256_set1_epi32(g.nc - 2));
  __m256i iv = _mm256_min_epi32(_mm256_cvttps_epi32(pv), _mm256_set1_epi32(g.nc - 2));
  c.fy = _mm256_sub_ps(py, _mm256_cvtepi32_ps(iy)); c.fu = _mm256_sub_ps(pu, _mm256_cvtepi32_ps(iu)); c.fv = _mm256_sub_ps(pv, _mm256_cvtepi32_ps(iv));
  __m256i nc = _mm256_set1_epi32(g.nc - 1);
  _mm256_store_si256((__m256i*)c.ix, _mm256_add_epi32(_mm256_mullo_epi32(_mm256_add_epi32(_mm256_mullo_epi32(iy, nc), iu), nc), iv));
}
static inline __m256 trilin(const float* cells, const CellPos& c, int rec, int off) {
  __m256 r[8]; for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(cells + (size_t)c.ix[i] * rec + off);
  transpose8(r);
  for (int i = 0; i < 4; i++) r[i] = lerp(r[i], r[i + 4], c.fy);
  return lerp(lerp(r[0], r[1], c.fv), lerp(r[2], r[3], c.fv), c.fu);
}

template <class K> static inline void rows8(int n, K k) {   // n rounded up; buffers are padded
  for (int x = 0; x < n; x += 8) k(x);
}

void lumaRow(const Model& m, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* o, int n) {
  const __m256 cs = _mm256_set1_ps(1.f / (224.f * (1 << (m.fineBits - 8)))), co = _mm256_set1_ps(-128.f / 224.f);
  rows8(n, [&](int x) {
    __m256i y = load8(fy + x), u = load8(fu + x), v = load8(fv + x);
    CellPos c; locate(m.L, y, u, v, c);
    alignas(32) uint32_t iy[8]; _mm256_store_si256((__m256i*)iy, y);
    __m256 a, b, d; loadRec4(m.lum.data(), iy, 4, 0, a, b, d);
    __m256 U = _mm256_fmadd_ps(_mm256_cvtepi32_ps(u), cs, co), V = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), cs, co);
    a = _mm256_fmadd_ps(d, V, _mm256_fmadd_ps(b, U, a));
    _mm256_storeu_ps(o + x, _mm256_add_ps(a, trilin(m.L.cells.data(), c, 8, 0)));
    if (m.exact) {
      int hit = 0; for (int i = 0; i < 8; i++) hit |= m.L.bad[c.ix[i]] << i;
      if (hit) { float e[3][8], w[8]; _mm256_storeu_ps(w, trilin(m.L.w.data(), c, 8, 0)); rgbRow(m.rgb, fy + x, fu + x, fv + x, e[0], e[1], e[2], 8); for (int i = 0; i < 8; i++) if (hit >> i & 1) o[x + i] += w[i] * (e[0][i] - o[x + i]); }
    }
  });
}
void chromaRow(const Model& m, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* ou, float* ov, int n) {
  const __m256 cs = _mm256_set1_ps(1.f / (224.f * (1 << (m.fineBits - 8)))), co = _mm256_set1_ps(-128.f / 224.f);
  rows8(n, [&](int x) {
    __m256i y = load8(fy + x), u = load8(fu + x), v = load8(fv + x);
    CellPos c; locate(m.C, y, u, v, c);
    alignas(32) uint32_t iy[8]; _mm256_store_si256((__m256i*)iy, y);
    __m256 U = _mm256_fmadd_ps(_mm256_cvtepi32_ps(u), cs, co), V = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), cs, co);
    for (int k = 0; k < 2; k++) {
      __m256 a, b, d; loadRec4(m.chr.data(), iy, 8, 4 * k, a, b, d);
      a = _mm256_fmadd_ps(d, V, _mm256_fmadd_ps(b, U, a));
      _mm256_storeu_ps((k ? ov : ou) + x, _mm256_add_ps(a, trilin(m.C.cells.data(), c, 16, 8 * k)));
    }
    if (m.exact) {
      int hit = 0; for (int i = 0; i < 8; i++) hit |= m.C.bad[c.ix[i]] << i;
      if (hit) { float e[3][8], w[8]; _mm256_storeu_ps(w, trilin(m.C.w.data(), c, 8, 0)); rgbRow(m.rgb, fy + x, fu + x, fv + x, e[0], e[1], e[2], 8); for (int i = 0; i < 8; i++) if (hit >> i & 1) ou[x + i] += w[i] * (e[1][i] - ou[x + i]), ov[x + i] += w[i] * (e[2][i] - ov[x + i]); }
    }
  });
}

// Conventional path: YUV -> RGB -> tetrahedral 3D LUT -> YUV
void rgbRow(const RgbPath& r, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* oy, float* ou, float* ov, int n) {
  const float s8 = 1.f / (1 << (r.fineBits - 8)); const Cube& c = r.cube; const int N = c.n;
  const float kr = r.in.kr, kb = r.in.kb, kg = 1 - kr - kb;
  const __m256 ys = _mm256_set1_ps(s8 / 219), yo = _mm256_set1_ps(-16.f / 219), cs = _mm256_set1_ps(s8 / 224), co = _mm256_set1_ps(-128.f / 224);
  const __m256 rv = _mm256_set1_ps(2 * (1 - kr)), bu = _mm256_set1_ps(2 * (1 - kb));
  const __m256 gv = _mm256_set1_ps(-2 * (1 - kr) * kr / kg), gu = _mm256_set1_ps(-2 * (1 - kb) * kb / kg);
  __m256 sc[3], of[3]; for (int k = 0; k < 3; k++) { float q = (N - 1) / (c.dmax[k] - c.dmin[k]); sc[k] = _mm256_set1_ps(q); of[k] = _mm256_set1_ps(-c.dmin[k] * q); }
  const __m256 zero = _mm256_setzero_ps(), top = _mm256_set1_ps((float)(N - 1)), one = _mm256_set1_ps(1);
  const __m256i lim = _mm256_set1_epi32(N - 2), s0 = _mm256_set1_epi32(4), s1 = _mm256_set1_epi32(4 * N), s2 = _mm256_set1_epi32(4 * N * N);
  const __m256i all = _mm256_add_epi32(_mm256_add_epi32(s0, s1), s2);
  const __m256 Kr = _mm256_set1_ps(r.out.kr), Kb = _mm256_set1_ps(r.out.kb), Kg = _mm256_set1_ps(1 - r.out.kr - r.out.kb);
  const __m256 cu = _mm256_set1_ps(0.5f / (1 - r.out.kb)), cv = _mm256_set1_ps(0.5f / (1 - r.out.kr));
  rows8(n, [&](int x) {
    __m256 Y = _mm256_fmadd_ps(_mm256_cvtepi32_ps(load8(fy + x)), ys, yo);
    __m256 U = _mm256_fmadd_ps(_mm256_cvtepi32_ps(load8(fu + x)), cs, co), V = _mm256_fmadd_ps(_mm256_cvtepi32_ps(load8(fv + x)), cs, co);
    __m256 p[3] = {_mm256_fmadd_ps(V, rv, Y), _mm256_fmadd_ps(U, gu, _mm256_fmadd_ps(V, gv, Y)), _mm256_fmadd_ps(U, bu, Y)}, f[3]; __m256i i[3];
    for (int k = 0; k < 3; k++) {
      __m256 q = _mm256_min_ps(top, _mm256_max_ps(zero, _mm256_fmadd_ps(p[k], sc[k], of[k])));
      i[k] = _mm256_min_epi32(_mm256_cvttps_epi32(q), lim); f[k] = _mm256_sub_ps(q, _mm256_cvtepi32_ps(i[k]));
    }
    __m256i base = _mm256_add_epi32(_mm256_slli_epi32(i[0], 2), _mm256_add_epi32(_mm256_mullo_epi32(i[1], s1), _mm256_mullo_epi32(i[2], s2)));
    __m256 mx = _mm256_max_ps(f[0], _mm256_max_ps(f[1], f[2])), mn = _mm256_min_ps(f[0], _mm256_min_ps(f[1], f[2]));
    __m256 md = _mm256_sub_ps(_mm256_add_ps(f[0], _mm256_add_ps(f[1], f[2])), _mm256_add_ps(mx, mn));
    __m256 rg = _mm256_cmp_ps(f[0], f[1], _CMP_GE_OQ), gb = _mm256_cmp_ps(f[1], f[2], _CMP_GE_OQ), rb = _mm256_cmp_ps(f[0], f[2], _CMP_GE_OQ);
    // stride of the largest and of the smallest fraction
    __m256 S0 = _mm256_castsi256_ps(s0), S1 = _mm256_castsi256_ps(s1), S2 = _mm256_castsi256_ps(s2);
    __m256i hi = _mm256_castps_si256(_mm256_blendv_ps(_mm256_blendv_ps(S2, S1, gb), _mm256_blendv_ps(S2, S0, rb), rg));
    __m256i lo = _mm256_castps_si256(_mm256_blendv_ps(_mm256_blendv_ps(S1, S0, _mm256_xor_ps(rb, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))), _mm256_blendv_ps(S1, S2, gb), rg));
    // rg && !gb: smallest is g; rg && gb: b. !rg && rb: b smallest (g>r>=b); !rg && !rb: r smallest
    lo = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(lo), S2, _mm256_andnot_ps(rg, rb)));
    alignas(32) uint32_t a0[8], a1[8], a2[8], a3[8]; alignas(32) float w[4][8];
    _mm256_store_si256((__m256i*)a0, base); _mm256_store_si256((__m256i*)a1, _mm256_add_epi32(base, hi));
    __m256i e = _mm256_add_epi32(base, all); _mm256_store_si256((__m256i*)a3, e); _mm256_store_si256((__m256i*)a2, _mm256_sub_epi32(e, lo));
    _mm256_store_ps(w[0], _mm256_sub_ps(one, mx)); _mm256_store_ps(w[1], _mm256_sub_ps(mx, md)); _mm256_store_ps(w[2], _mm256_sub_ps(md, mn)); _mm256_store_ps(w[3], mn);
    const float* L = c.v.data(); __m128 q[8];
    for (int k = 0; k < 8; k++)
      q[k] = _mm_fmadd_ps(_mm_loadu_ps(L + a0[k]), _mm_broadcast_ss(&w[0][k]), _mm_fmadd_ps(_mm_loadu_ps(L + a1[k]), _mm_broadcast_ss(&w[1][k]),
             _mm_fmadd_ps(_mm_loadu_ps(L + a2[k]), _mm_broadcast_ss(&w[2][k]), _mm_mul_ps(_mm_loadu_ps(L + a3[k]), _mm_broadcast_ss(&w[3][k])))));
    __m256 z[4]; for (int k = 0; k < 4; k++) z[k] = _mm256_insertf128_ps(_mm256_castps128_ps256(q[k]), q[k + 4], 1);
    __m256 l0 = _mm256_unpacklo_ps(z[0], z[1]), h0 = _mm256_unpackhi_ps(z[0], z[1]), l1 = _mm256_unpacklo_ps(z[2], z[3]), h1 = _mm256_unpackhi_ps(z[2], z[3]);
    __m256 R = _mm256_shuffle_ps(l0, l1, 0x44), G = _mm256_shuffle_ps(l0, l1, 0xEE), B = _mm256_shuffle_ps(h0, h1, 0x44);
    Y = _mm256_fmadd_ps(R, Kr, _mm256_fmadd_ps(G, Kg, _mm256_mul_ps(B, Kb)));
    _mm256_storeu_ps(oy + x, Y); _mm256_storeu_ps(ou + x, _mm256_mul_ps(_mm256_sub_ps(B, Y), cu)); _mm256_storeu_ps(ov + x, _mm256_mul_ps(_mm256_sub_ps(R, Y), cv));
  });
}

void markExact(Model& m, const Cube& cube, const Matrix& in, float tol) {
  m.exact = false; m.rgb.cube = cube; m.rgb.in = in; m.rgb.out = m.out; m.rgb.fineBits = m.fineBits; m.rgb.bits = m.bits;
  for (int ch = 0; ch < 2; ch++) {
    Grid& g = ch ? m.C : m.L; const int K = 6, a = g.ny - 1, b = g.nc - 1;
    // K codes per cell and axis, first and last included
    auto codes = [&](const std::vector<float>& p, int n) {
      std::vector<uint16_t> r((size_t)n * K); int FN = (int)p.size();
      for (int i = 0; i < n; i++) {
        int lo = (int)(std::lower_bound(p.begin(), p.end(), (float)i) - p.begin()), hi = (int)(std::lower_bound(p.begin(), p.end(), (float)(i + 1)) - p.begin()) - 1;
        lo = std::min(lo, FN - 1); hi = std::clamp(hi, lo, FN - 1);
        for (int k = 0; k < K; k++) r[(size_t)i * K + k] = (uint16_t)(lo + (hi - lo) * k / (K - 1));
      }
      return r; };
    const auto cy = codes(g.py, a), cu = codes(g.pu, b), cv = codes(g.pv, b);
    g.bad.assign((size_t)a * b * b, 0);
    parallelFor(a * b, 0, [&](int j) {
      const int y = j / b, u = j % b; uint16_t f[3][K * K * K + 16]; float o[3][K * K * K + 16], e[3][K * K * K + 16];
      for (int v = 0; v < b; v++) {
        int n = 0; for (int i = 0; i < K; i++) for (int k = 0; k < K; k++) for (int l = 0; l < K; l++, n++) f[0][n] = cy[y * K + i], f[1][n] = cu[u * K + k], f[2][n] = cv[v * K + l];
        for (int i = n; i < n + 8; i++) for (int k = 0; k < 3; k++) f[k][i] = f[k][n - 1];
        rgbRow(m.rgb, f[0], f[1], f[2], e[0], e[1], e[2], n); float d = 0;
        if (!ch) { lumaRow(m, f[0], f[1], f[2], o[0], n); for (int i = 0; i < n; i++) d = std::max(d, std::fabs(o[0][i] - e[0][i]) * 876); }
        else { chromaRow(m, f[0], f[1], f[2], o[1], o[2], n); for (int i = 0; i < n; i++) d = std::max({d, std::fabs(o[1][i] - e[1][i]) * 896, std::fabs(o[2][i] - e[2][i]) * 896}); }
        g.bad[(size_t)j * b + v] = d > tol;
      }
    });
    // corners of bad cells take the cube; every cell that has such a corner fades towards it
    std::vector<uint8_t> node((size_t)g.ny * g.nc * g.nc, 0); g.w.assign(g.bad.size() * 8, 0.f);
    auto corner = [&](int y, int u, int v, int k) { return ((size_t)(y + (k >> 2)) * g.nc + u + (k >> 1 & 1)) * g.nc + v + (k & 1); };
    auto each = [&](auto f) { size_t i = 0; for (int y = 0; y < a; y++) for (int u = 0; u < b; u++) for (int v = 0; v < b; v++, i++) for (int k = 0; k < 8; k++) f(i, k, corner(y, u, v, k)); };
    each([&](size_t i, int, size_t q) { node[q] |= g.bad[i]; });
    each([&](size_t i, int k, size_t q) { g.w[i * 8 + k] = node[q]; g.bad[i] |= node[q]; });
  }
  m.exact = true;
  if (m.fast.ok) {                                // integer path: the mark is bit 0 of the first corner
    for (size_t i = 0; i < m.L.bad.size(); i++) { int16_t& c = m.fast.cellsL[i * 8]; c = (int16_t)((c & ~1) | m.L.bad[i]); }
    auto q14 = [](const std::vector<float>& w, std::vector<int16_t>& o) { o.resize(w.size()); for (size_t i = 0; i < w.size(); i++) o[i] = (int16_t)(w[i] * 16383); };
    q14(m.L.w, m.fast.wL); q14(m.C.w, m.fast.wC);
    for (size_t i = 0; i < m.C.bad.size(); i++) { int16_t& c = m.fast.cellsC[i * 16]; c = (int16_t)((c & ~1) | m.C.bad[i]); }
  }
}

// ---------------------------------------------------------------- 4:2:0 / 4:2:2 frames
template <class T> static void storeRow(const float* s, uint8_t* d8, int n, int bits, bool chroma) {
  T* d = (T*)d8; const float k = (float)(1 << (bits - 8)), sc = (chroma ? 224.f : 219.f) * k, of = (chroma ? 128.f : 16.f) * k;
  const __m256 S = _mm256_set1_ps(sc), O = _mm256_set1_ps(of); const __m256i mx = _mm256_set1_epi32((1 << bits) - 1);
  int x = 0;
  for (; x + 8 <= n; x += 8) {
    __m256i i = _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(s + x), S, O));
    i = _mm256_min_epi32(mx, _mm256_max_epi32(i, _mm256_setzero_si256()));
    __m128i p = _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
    if (sizeof(T) == 2) _mm_storeu_si128((__m128i*)(d + x), p); else _mm_storel_epi64((__m128i*)(d + x), _mm_packus_epi16(p, p));
  }
  for (; x < n; x++) d[x] = (T)std::clamp((int)std::lrint(s[x] * sc + of), 0, (1 << bits) - 1);
}
static void store(const float* s, uint8_t* d, int n, int bits, bool chroma) { bits == 8 ? storeRow<uint8_t>(s, d, n, bits, chroma) : storeRow<uint16_t>(s, d, n, bits, chroma); }

// luma codes -> fine codes
template <class T> static void fineLuma(const T* s, uint16_t* d, int w, int up) { for (int x = 0; x < w; x++) d[x] = (uint16_t)(s[x] << up); }
// chroma bilinearly at the luma positions of row y
template <class T> static void fineChroma(const uint8_t* p, int pitch, int cw, int ch, int y, int siting, int down, uint32_t* t, uint16_t* d) {
  int k = y >> 1, k2, a, b;
  if (siting == C422) { k = k2 = y; a = 4; b = 0; }
  else if (siting == LEFT) { k2 = std::clamp((y & 1) ? k + 1 : k - 1, 0, ch - 1); a = 3; b = 1; }
  else { k2 = std::min((y & 1) ? k + 1 : k, ch - 1); a = 2; b = 2; }
  const T *r = (const T*)(p + (ptrdiff_t)k * pitch), *q = (const T*)(p + (ptrdiff_t)k2 * pitch);
  for (int x = 0; x < cw; x++) t[x] = a * r[x] + b * q[x];
  t[cw] = t[cw - 1];
  for (int x = 0; x < cw; x++) { d[2 * x] = (uint16_t)((t[x] * 2) >> down); d[2 * x + 1] = (uint16_t)((t[x] + t[x + 1]) >> down); }
}
template <class T> static void copyFine(const uint8_t* s8, uint16_t* d, int w, int up) { fineLuma((const T*)s8, d, w, up); }

struct Buf { std::vector<float> f; std::vector<uint16_t> u; std::vector<uint32_t> t; };

template <class T> static void processT(const Model& m, const Planes& p, int siting, int taps, int y0, int y1) {
  const int w = p.w, cw = w / 2, vs = siting == C422 ? 0 : 1, ch = p.h >> vs, W = w + 64, bits = p.bits, fb = m.fineBits, up = fb - bits, down = bits + 3 - fb;
  std::vector<uint16_t> fy(W), fu(W), fv(W), cy(W), cy2(W), cu(W), cv(W); std::vector<uint32_t> t(W), mean(W);
  std::vector<float> oy(W), a(W), b(W), a2(W), b2(W);
  auto src = [&](int pl, int y) { return (const T*)(p.src[pl] + (ptrdiff_t)y * p.srcPitch[pl]); };
  for (int y = y0; y < y1; y++) {
    fineLuma(src(0, y), fy.data(), w, up);
    fineChroma<T>(p.src[1], p.srcPitch[1], cw, ch, y, siting, down, t.data(), fu.data());
    fineChroma<T>(p.src[2], p.srcPitch[2], cw, ch, y, siting, down, t.data(), fv.data());
    lumaRow(m, fy.data(), fu.data(), fv.data(), oy.data(), w);
    store(oy.data(), p.dst[0] + (ptrdiff_t)y * p.dstPitch[0], w, p.bitsOut, false);
  }
  for (int k = y0 >> vs; k < y1 >> vs; k++) {
    fineLuma(src(1, k), cu.data(), cw, up); fineLuma(src(2, k), cv.data(), cw, up);
    const T* r[3]; int rw[3], nr;
    if (siting == C422) { r[0] = src(0, k); rw[0] = 4; nr = 1; }
    else if (siting == LEFT) { r[0] = src(0, 2 * k); r[1] = src(0, 2 * k + 1); rw[0] = rw[1] = 2; nr = 2; }
    else { r[0] = src(0, std::max(0, 2 * k - 1)); r[1] = src(0, 2 * k); r[2] = src(0, 2 * k + 1); rw[0] = rw[2] = 1; rw[1] = 2; nr = 3; }
    // vertical weights sum to 4, horizontal 1 2 1 -> 16
    for (int x = 0; x < w; x++) { uint32_t s = 0; for (int i = 0; i < nr; i++) s += rw[i] * r[i][x]; t[x] = s; }
    const int sh = down + 1, rnd = 1 << (sh - 1);
    mean[0] = 3 * t[0] + t[1];
    for (int x = 1; x < cw; x++) mean[x] = t[2 * x - 1] + 2 * t[2 * x] + t[2 * x + 1];
    if (taps == 1) {
      for (int x = 0; x < cw; x++) cy[x] = (uint16_t)std::min<uint32_t>((mean[x] + rnd) >> sh, (1 << fb) - 1);
      chromaRow(m, cy.data(), cu.data(), cv.data(), a.data(), b.data(), cw);
    } else {
      const float is = 1.f / (1 << sh), top = (float)((1 << fb) - 1);
      for (int x = 0; x < cw; x++) {
        int xl = x ? 2 * x - 1 : 0; float mu = mean[x] * (1.f / 16), s = 0;
        for (int i = 0; i < nr; i++) { float d0 = r[i][xl] - mu, d1 = r[i][2 * x] - mu, d2 = r[i][2 * x + 1] - mu; s += rw[i] * (d0 * d0 + 2 * d1 * d1 + d2 * d2); }
        float sd = std::sqrt(s * (1.f / 16)) * 16, M = (float)mean[x];
        cy[x] = (uint16_t)std::max(0.f, (M - sd) * is + 0.5f); cy2[x] = (uint16_t)std::min(top, (M + sd) * is + 0.5f);
      }
      chromaRow(m, cy.data(), cu.data(), cv.data(), a.data(), b.data(), cw);
      chromaRow(m, cy2.data(), cu.data(), cv.data(), a2.data(), b2.data(), cw);
      for (int x = 0; x < cw; x++) { a[x] = 0.5f * (a[x] + a2[x]); b[x] = 0.5f * (b[x] + b2[x]); }
    }
    store(a.data(), p.dst[1] + (ptrdiff_t)k * p.dstPitch[1], cw, p.bitsOut, true);
    store(b.data(), p.dst[2] + (ptrdiff_t)k * p.dstPitch[2], cw, p.bitsOut, true);
  }
}
void processFrame(const Model& m, const Planes& p, int siting, int taps, int y0, int y1) {
  p.bits == 8 ? processT<uint8_t>(m, p, siting, taps, y0, y1) : processT<uint16_t>(m, p, siting, taps, y0, y1);
}

template <class T> static void rgbT(const RgbPath& m, const Planes& p, int siting, int y0, int y1) {
  const int w = p.w, cw = w / 2, vs = siting == C422 ? 0 : 1, ch = p.h >> vs, W = w + 64, fb = m.fineBits, up = fb - p.bits, down = p.bits + 3 - fb;
  std::vector<uint16_t> fy(W), fu(W), fv(W); std::vector<uint32_t> t(W);
  std::vector<float> oy(W), U[3], V[3], a(W), b(W), s(W), q(W); for (int i = 0; i < 3; i++) U[i].resize(W), V[i].resize(W);
  auto row = [&](int y, int slot, bool out) {
    fineLuma((const T*)(p.src[0] + (ptrdiff_t)y * p.srcPitch[0]), fy.data(), w, up);
    fineChroma<T>(p.src[1], p.srcPitch[1], cw, ch, y, siting, down, t.data(), fu.data());
    fineChroma<T>(p.src[2], p.srcPitch[2], cw, ch, y, siting, down, t.data(), fv.data());
    rgbRow(m, fy.data(), fu.data(), fv.data(), oy.data(), U[slot].data(), V[slot].data(), w);
    if (out) store(oy.data(), p.dst[0] + (ptrdiff_t)y * p.dstPitch[0], w, p.bitsOut, false);
  };
  int prev = 2;                                   // slot of row 2k-1 (top-left siting)
  if (siting == TOPLEFT) row(std::max(0, y0 - 1), prev, false);
  for (int k = y0 >> vs; k < y1 >> vs; k++) {
    int s1 = prev == 2 ? 1 : 2;
    if (siting == C422) row(k, 0, true); else { row(2 * k, 0, true); row(2 * k + 1, s1, true); }
    for (int pl = 0; pl < 2; pl++) {
      const float *r0 = (pl ? V : U)[0].data(), *r1 = (pl ? V : U)[s1].data(), *rp = (pl ? V : U)[prev].data();
      if (siting == C422) std::copy(r0, r0 + w, s.begin());
      else if (siting == LEFT) for (int x = 0; x < w; x++) s[x] = 0.5f * (r0[x] + r1[x]);
      else for (int x = 0; x < w; x++) s[x] = 0.5f * r0[x] + 0.25f * (rp[x] + r1[x]);
      a[0] = 0.75f * s[0] + 0.25f * s[1];
      for (int x = 1; x < cw; x++) a[x] = 0.25f * (s[2 * x - 1] + s[2 * x + 1]) + 0.5f * s[2 * x];
      store(a.data(), p.dst[1 + pl] + (ptrdiff_t)k * p.dstPitch[1 + pl], cw, p.bitsOut, true);
    }
    prev = s1;
  }
}
void processRgb(const RgbPath& r, const Planes& p, int siting, int y0, int y1) {
  p.bits == 8 ? rgbT<uint8_t>(r, p, siting, y0, y1) : rgbT<uint16_t>(r, p, siting, y0, y1);
}

// ---------------------------------------------------------------- 16-bit integer path
void buildFast(Model& m) {
  Fast& F = m.fast; F = Fast(); const int FN = 1 << m.fineBits, mid = FN / 2;
  auto cellsOf = [](const Grid& g) { return (size_t)(g.ny - 1) * (g.nc - 1) * (g.nc - 1); };
  if (m.L.nc > 65 || m.C.nc > 65 || m.L.ny > 65 || m.C.ny > 65) return;
  F.wide = cellsOf(m.L) > 65535 || cellsOf(m.C) > 65535;
  for (int f = 0; f < FN; f += FN / 64) if (m.lum[(size_t)f * 4 + 1] != 0 || m.lum[(size_t)f * 4 + 2] != 0 || m.chr[(size_t)f * 8 + 1] != m.chr[1]) return;
  auto q10 = [](float p, int n) { return (uint16_t)std::clamp((int)std::lrint(p * 1024), 0, (n - 1) * 1024 - 1); };
  auto axis = [&](const std::vector<float>& p, int n) { std::vector<uint16_t> r(FN); for (int i = 0; i < FN; i++) r[i] = q10(p[i], n); return r; };
  auto y16 = [](float y) { return (uint32_t)std::clamp((int)std::lrint((y * 219 + 16) * 256), 0, 65535); };
  auto c16 = [](float c) { return (uint32_t)std::clamp((int)std::lrint((c * 224 + 128) * 256), 0, 65535); };
  // corrections are signed 16 bit: without a curve the luma grid holds all of 0..1 and has to be centred
  float mn = 0, mx = 0; for (float x : m.L.cells) { mn = std::min(mn, x); mx = std::max(mx, x); }
  bool curve = false; for (int i = 0; i < FN; i++) curve |= m.lum[(size_t)i * 4] != 0;
  const float mean = curve ? 0.f : 0.5f * (mn + mx);
  std::vector<float> cellsL(m.L.cells); if (mean != 0) for (float& x : cellsL) x -= mean;
  F.ly.resize(FN); F.cofs.resize(FN);
  for (int i = 0; i < FN; i++) {
    F.ly[i] = y16(m.lum[(size_t)i * 4] + mean) | (uint32_t)q10(m.L.py[i], m.L.ny) << 16;
    F.cofs[i] = c16(m.chr[(size_t)i * 8]) | c16(m.chr[(size_t)i * 8 + 4]) << 16;
  }
  F.lu = axis(m.L.pu, m.L.nc); F.lv = axis(m.L.pv, m.L.nc); F.cy = axis(m.C.py, m.C.ny); F.cu = axis(m.C.pu, m.C.nc); F.cv = axis(m.C.pv, m.C.nc);
  auto pack = [](const std::vector<float>& c, float scale, int minSh, std::vector<int16_t>& o) {
    float mx = 0; for (float x : c) mx = std::max(mx, std::fabs(x));
    int sh = minSh; while (sh < 3 && mx * scale > 16383.f * (1 << sh)) sh++;
    o.resize(c.size()); const float k = scale / (1 << sh);
    for (size_t i = 0; i < c.size(); i++) o[i] = (int16_t)std::lrint(std::clamp(c[i] * k, -16383.f, 16383.f));
    return sh;
  };
  F.shL = pack(cellsL, 219.f * 256, 0, F.cellsL);
  const float M[4] = {m.chr[1], m.chr[2], m.chr[5], m.chr[6]}; int ms = 0;
  for (float x : M) while (ms < 3 && std::fabs(x) >= 0.999f * (1 << ms)) ms++;
  F.shC = pack(m.C.cells, 224.f * 256, ms, F.cellsC);
  for (int i = 0; i < 4; i++) F.mat[i] = (int16_t)std::lrint(std::clamp(M[i] * 32768.f / (1 << F.shC), -32767.f, 32767.f));
  (void)mid; F.ok = true;
}

typedef __m256i I;
static inline I lerp16(I a, I b, I t) { return _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), t)); }
static inline I ld(const void* p) { return _mm256_loadu_si256((const I*)p); }
template <class IX> struct Loc16 { I fy, fu, fv; alignas(32) IX ix[16]; };
template <class IX> static inline void locate16(I y, I u, I v, int nc, Loc16<IX>& l) {
  const I m = _mm256_set1_epi16(1023), n = _mm256_set1_epi16((short)nc);
  l.fy = _mm256_slli_epi16(_mm256_and_si256(y, m), 5); l.fu = _mm256_slli_epi16(_mm256_and_si256(u, m), 5); l.fv = _mm256_slli_epi16(_mm256_and_si256(v, m), 5);
  I i = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_srli_epi16(y, 10), n), _mm256_srli_epi16(u, 10));
  if (sizeof(IX) == 2) { _mm256_store_si256((I*)l.ix, _mm256_add_epi16(_mm256_mullo_epi16(i, n), _mm256_srli_epi16(v, 10))); return; }
  const I n32 = _mm256_set1_epi32(nc), w = _mm256_srli_epi16(v, 10);
  auto part = [&](__m128i a, __m128i b) { return _mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(a), n32), _mm256_cvtepu16_epi32(b)); };
  _mm256_store_si256((I*)l.ix, part(_mm256_castsi256_si128(i), _mm256_castsi256_si128(w)));
  _mm256_store_si256((I*)(l.ix + 8), part(_mm256_extracti128_si256(i, 1), _mm256_extracti128_si256(w, 1)));
}
template <class IX> static inline I trilin16(const int16_t* cells, const Loc16<IX>& l, int rec, int off, I* first = nullptr) {
  I r[8], a[8], b[8];
  const int16_t* base = cells + off;
  for (int i = 0; i < 8; i++) r[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(base + (size_t)l.ix[i] * rec))), _mm_loadu_si128((const __m128i*)(base + (size_t)l.ix[i + 8] * rec)), 1);
  for (int i = 0; i < 4; i++) { a[2*i] = _mm256_unpacklo_epi16(r[2*i], r[2*i+1]); a[2*i+1] = _mm256_unpackhi_epi16(r[2*i], r[2*i+1]); }
  for (int i = 0; i < 2; i++) {
    b[4*i] = _mm256_unpacklo_epi32(a[4*i], a[4*i+2]); b[4*i+1] = _mm256_unpackhi_epi32(a[4*i], a[4*i+2]);
    b[4*i+2] = _mm256_unpacklo_epi32(a[4*i+1], a[4*i+3]); b[4*i+3] = _mm256_unpackhi_epi32(a[4*i+1], a[4*i+3]);
  }
  for (int i = 0; i < 4; i++) { r[2*i] = _mm256_unpacklo_epi64(b[i], b[i+4]); r[2*i+1] = _mm256_unpackhi_epi64(b[i], b[i+4]); }
  if (first) *first = r[0];
  I q0 = lerp16(r[0], r[4], l.fy), q1 = lerp16(r[1], r[5], l.fy), q2 = lerp16(r[2], r[6], l.fy), q3 = lerp16(r[3], r[7], l.fy);
  return lerp16(lerp16(q0, q1, l.fv), lerp16(q2, q3, l.fv), l.fu);
}
static inline I shlSat(I x, int s) { for (; s > 0; s--) x = _mm256_adds_epi16(x, x); return x; }
template <class T> static inline I loadPix(const T* p);
template <> inline I loadPix<uint16_t>(const uint16_t* p) { return ld(p); }
template <> inline I loadPix<uint8_t>(const uint8_t* p) { return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p)); }
// 16-bit code -> output depth; n < 16 writes only the valid pixels
template <class T> static inline void storePix(T* d, I x, int bits, int n) {
  const int s = 16 - bits;
  if (s) x = _mm256_srl_epi16(_mm256_adds_epu16(x, _mm256_set1_epi16((short)(1 << (s - 1)))), _mm_cvtsi32_si128(s));
  if (sizeof(T) == 1) x = _mm256_permute4x64_epi64(_mm256_packus_epi16(x, x), 0xD8);
  if (n >= 16) { if (sizeof(T) == 2) _mm256_storeu_si256((I*)d, x); else _mm_storeu_si128((__m128i*)d, _mm256_castsi256_si128(x)); }
  else { alignas(32) uint8_t t[32]; _mm256_store_si256((I*)t, x); memcpy(d, t, n * sizeof(T)); }
}

// float results of 16 pixels -> 16-bit codes
static inline I codes16(const float* s, float sc, float of) {
  const __m256 S = _mm256_set1_ps(sc * 256), O = _mm256_set1_ps(of * 256);
  return _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(s), S, O)), _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(s + 8), S, O))), 0xD8);
}
// table -> cube, w = 0..16383
static inline I fade(I table, I cube, I w) {
  w = _mm256_slli_epi16(w, 2); return _mm256_add_epi16(table, _mm256_sub_epi16(_mm256_mulhi_epu16(cube, w), _mm256_mulhi_epu16(table, w)));
}
static inline I markOf(I first) { return _mm256_srai_epi16(_mm256_slli_epi16(first, 15), 15); }

template <class IX, class T, class TO> static void fastT(const Model& m, const Planes& p, int siting, int y0, int y1) {
  const Fast& F = m.fast; const int w = p.w, cw = w / 2, vs = siting == C422 ? 0 : 1, ch = p.h >> vs, bits = p.bits, fb = m.fineBits, up = fb - bits, W = cw + 48;
  const __m128i upc = _mm_cvtsi32_si128(up); const I x80 = _mm256_set1_epi16((short)0x8000);
  auto src = [&](int pl, int y) { return (const T*)(p.src[pl] + (ptrdiff_t)y * p.srcPitch[pl]); };
  // chroma positions on the luma grid, three rows cached
  std::vector<uint16_t> mem((size_t)W * 6), yb(2 * W + 32), my(W), py(W), pu(W), pv(W), cu(W), cv(W), last(2 * W + 32);
  int have[3] = {-1, -1, -1};
  auto posRow = [&](int k, int pl) { return mem.data() + (size_t)W * ((k % 3) * 2 + pl); };
  auto need = [&](int k) {
    if (have[k % 3] == k) return; have[k % 3] = k;
    const T *u = src(1, k), *v = src(2, k); uint16_t *a = posRow(k, 0), *b = posRow(k, 1); const uint16_t *tu = F.lu.data(), *tv = F.lv.data();
    const int msk = (1 << bits) - 1;
    for (int x = 0; x < cw; x++) { a[x] = tu[(u[x] & msk) << up]; b[x] = tv[(v[x] & msk) << up]; }
    for (int x = cw; x < W; x++) { a[x] = a[cw - 1]; b[x] = b[cw - 1]; }
  };
  const I inMask = _mm256_set1_epi16((short)((1 << bits) - 1));
  auto rowPtr = [&](const T* s, int x, int n) -> I {   // safe load near the right edge
    if (x + 16 <= n) return _mm256_and_si256(loadPix<T>(s + x), inMask);
    T t[16]; for (int i = 0; i < 16; i++) t[i] = s[std::min(x + i, n - 1)];
    return _mm256_and_si256(loadPix<T>(t), inMask);
  };
  for (int y = y0; y < y1; y++) {
    int k = y >> vs, k2 = siting == C422 ? k : siting == LEFT ? std::clamp((y & 1) ? k + 1 : k - 1, 0, ch - 1) : std::min((y & 1) ? k + 1 : k, ch - 1);
    need(k); need(k2);
    const uint16_t *u0 = posRow(k, 0), *v0 = posRow(k, 1), *u1 = posRow(k2, 0), *v1 = posRow(k2, 1);
    const T* s = src(0, y); TO* d = (TO*)(p.dst[0] + (ptrdiff_t)y * p.dstPitch[0]);
    auto vert = [&](const uint16_t* a, const uint16_t* b, int x) { I A = ld(a + x); if (siting == C422) return A; I B = _mm256_avg_epu16(A, ld(b + x)); return siting == LEFT ? _mm256_avg_epu16(A, B) : B; };
    for (int x = 0; x < w; x += 32) {
      const int c = x >> 1;
      I U = vert(u0, u1, c), V = vert(v0, v1, c);
      I Uo = _mm256_avg_epu16(U, vert(u0, u1, c + 1)), Vo = _mm256_avg_epu16(V, vert(v0, v1, c + 1));
      I ul = _mm256_unpacklo_epi16(U, Uo), uh = _mm256_unpackhi_epi16(U, Uo), vl = _mm256_unpacklo_epi16(V, Vo), vh = _mm256_unpackhi_epi16(V, Vo);
      I pu2[2] = {_mm256_permute2x128_si256(ul, uh, 0x20), _mm256_permute2x128_si256(ul, uh, 0x31)}, pv2[2] = {_mm256_permute2x128_si256(vl, vh, 0x20), _mm256_permute2x128_si256(vl, vh, 0x31)};
      for (int h = 0; h < 2; h++) {
        int xx = x + 16 * h; if (xx >= w) break;
        I f = _mm256_sll_epi16(rowPtr(s, xx, w), upc);
        I g0 = _mm256_i32gather_epi32((const int*)F.ly.data(), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(f)), 4);
        I g1 = _mm256_i32gather_epi32((const int*)F.ly.data(), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(f, 1)), 4);
        const I lo = _mm256_set1_epi32(0xFFFF);
        I cv16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(g0, lo), _mm256_and_si256(g1, lo)), 0xD8);
        I pos = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(g0, 16), _mm256_srli_epi32(g1, 16)), 0xD8);
        Loc16<IX> l; locate16(pos, pu2[h], pv2[h], m.L.nc - 1, l);
        I first, q = trilin16(F.cellsL.data(), l, 8, 0, &first), r = shlSat(q, F.shL - (F.shL > 0));
        I res = _mm256_adds_epi16(_mm256_xor_si256(cv16, x80), r);
        if (F.shL > 0) res = _mm256_adds_epi16(res, r);   // in two halves: a correction can be larger than the +-0.58 that fit 16 bit
        res = _mm256_xor_si256(res, x80);
        if (m.exact) {
          I hit = markOf(first);
          if (_mm256_movemask_epi8(hit)) {       // chroma as in fineChroma, at these 16 pixels
            const T *a = src(1, k), *b = src(1, k2), *e = src(2, k), *g = src(2, k2); const int wa = siting == C422 ? 4 : siting == LEFT ? 3 : 2, wb = 4 - wa, msk = (1 << bits) - 1, dn = bits + 3 - fb;
            alignas(32) uint16_t f3[3][16]; float o3[3][16]; _mm256_store_si256((I*)f3[0], f); uint32_t tu[9], tv[9];
            for (int i = 0; i < 9; i++) { int q = std::min((xx >> 1) + i, cw - 1); tu[i] = wa * (a[q] & msk) + wb * (b[q] & msk); tv[i] = wa * (e[q] & msk) + wb * (g[q] & msk); }
            for (int i = 0; i < 8; i++) { f3[1][2 * i] = (uint16_t)((tu[i] * 2) >> dn); f3[1][2 * i + 1] = (uint16_t)((tu[i] + tu[i + 1]) >> dn); f3[2][2 * i] = (uint16_t)((tv[i] * 2) >> dn); f3[2][2 * i + 1] = (uint16_t)((tv[i] + tv[i + 1]) >> dn); }
            rgbRow(m.rgb, f3[0], f3[1], f3[2], o3[0], o3[1], o3[2], 16);
            res = _mm256_blendv_epi8(res, fade(res, codes16(o3[0], 219, 16), trilin16(F.wL.data(), l, 8, 0)), hit);
          }
        }
        storePix<TO>(d + xx, res, p.bitsOut, w - xx);
      }
    }
  }
  const I m0 = _mm256_set1_epi16(F.mat[0]), m1 = _mm256_set1_epi16(F.mat[1]), m2 = _mm256_set1_epi16(F.mat[2]), m3 = _mm256_set1_epi16(F.mat[3]);
  const __m128i to16 = _mm_cvtsi32_si128(16 - bits);
  for (int k = y0 >> vs; k < y1 >> vs; k++) {
    // luma at the chroma position, 1 2 1 horizontally
    const T *r1 = src(0, k << vs), *r2 = siting == C422 ? r1 : src(0, 2 * k + 1), *r0 = siting == C422 ? r1 : src(0, std::max(0, 2 * k - 1)); const int maxf = (1 << fb) - 1;
    const int sh = bits + 4 - fb, rnd = 1 << (sh - 1);
    if (bits <= 12) {
      uint16_t* t = yb.data() + 1;
      for (int x = 0; x < w; x += 16) {
        I a = rowPtr(r1, x, w), b = rowPtr(r2, x, w), q;
        if (siting != TOPLEFT) { q = _mm256_add_epi16(a, b); q = _mm256_add_epi16(q, q); } else q = _mm256_add_epi16(_mm256_add_epi16(a, a), _mm256_add_epi16(b, rowPtr(r0, x, w)));
        _mm256_storeu_si256((I*)(t + x), q);
      }
      t[-1] = t[0]; const I one = _mm256_set1_epi16(1), R = _mm256_set1_epi32(rnd), M = _mm256_set1_epi16((short)maxf); const __m128i S = _mm_cvtsi32_si128(sh);
      for (int x = 0; x < cw; x += 16) {
        auto half = [&](const uint16_t* q) { return _mm256_srl_epi32(_mm256_add_epi32(R, _mm256_add_epi32(_mm256_madd_epi16(ld(q - 1), one), _mm256_madd_epi16(ld(q), one))), S); };
        I z = _mm256_permute4x64_epi64(_mm256_packus_epi32(half(t + 2 * x), half(t + 2 * x + 16)), 0xD8);
        _mm256_storeu_si256((I*)(my.data() + x), _mm256_min_epu16(z, M));
      }
    } else {
      auto v = [&](int x) { return siting != TOPLEFT ? 2u * (r1[x] + r2[x]) : 2u * r1[x] + r2[x] + r0[x]; };
      for (int x = 0; x < cw; x++) my[x] = (uint16_t)std::min<uint32_t>((v(std::max(0, 2 * x - 1)) + 2 * v(2 * x) + v(2 * x + 1) + rnd) >> sh, maxf);
    }
    const T *su = src(1, k), *sv = src(2, k); const uint16_t *tu = F.cu.data(), *tv = F.cv.data(), *ty = F.cy.data(); const int msk = (1 << bits) - 1;
    for (int x = 0; x < cw; x++) { pu[x] = tu[(su[x] & msk) << up]; pv[x] = tv[(sv[x] & msk) << up]; py[x] = ty[my[x]]; }
    for (int x = cw; x < ((cw + 15) & ~15); x++) { pu[x] = pu[cw - 1]; pv[x] = pv[cw - 1]; py[x] = py[cw - 1]; my[x] = my[cw - 1]; }
    TO *du = (TO*)(p.dst[1] + (ptrdiff_t)k * p.dstPitch[1]), *dv = (TO*)(p.dst[2] + (ptrdiff_t)k * p.dstPitch[2]);
    for (int x = 0; x < cw; x += 16) {
      Loc16<IX> l; locate16(ld(&py[x]), ld(&pu[x]), ld(&pv[x]), m.C.nc - 1, l);
      I g0 = _mm256_i32gather_epi32((const int*)F.cofs.data(), _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)&my[x])), 4);
      I g1 = _mm256_i32gather_epi32((const int*)F.cofs.data(), _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)&my[x + 8])), 4);
      const I lo = _mm256_set1_epi32(0xFFFF);
      I ou = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(g0, lo), _mm256_and_si256(g1, lo)), 0xD8);
      I ov = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(g0, 16), _mm256_srli_epi32(g1, 16)), 0xD8);
      I U = _mm256_xor_si256(_mm256_sll_epi16(rowPtr(su, x, cw), to16), x80), V = _mm256_xor_si256(_mm256_sll_epi16(rowPtr(sv, x, cw), to16), x80);
      I first, a = _mm256_adds_epi16(_mm256_adds_epi16(_mm256_mulhrs_epi16(U, m0), _mm256_mulhrs_epi16(V, m1)), trilin16(F.cellsC.data(), l, 16, 0, &first));
      I b = _mm256_adds_epi16(_mm256_adds_epi16(_mm256_mulhrs_epi16(U, m2), _mm256_mulhrs_epi16(V, m3)), trilin16(F.cellsC.data(), l, 16, 8));
      I ru = _mm256_xor_si256(_mm256_adds_epi16(_mm256_xor_si256(ou, x80), shlSat(a, F.shC)), x80), rv = _mm256_xor_si256(_mm256_adds_epi16(_mm256_xor_si256(ov, x80), shlSat(b, F.shC)), x80);
      if (m.exact) {
        I hit = markOf(first);
        if (_mm256_movemask_epi8(hit)) {
          uint16_t f3[2][16]; float o3[3][16]; for (int i = 0; i < 16; i++) { int q = std::min(x + i, cw - 1); f3[0][i] = (uint16_t)((su[q] & msk) << up); f3[1][i] = (uint16_t)((sv[q] & msk) << up); }
          rgbRow(m.rgb, &my[x], f3[0], f3[1], o3[0], o3[1], o3[2], 16);
          const I wt = trilin16(F.wC.data(), l, 8, 0);
          ru = _mm256_blendv_epi8(ru, fade(ru, codes16(o3[1], 224, 128), wt), hit); rv = _mm256_blendv_epi8(rv, fade(rv, codes16(o3[2], 224, 128), wt), hit);
        }
      }
      storePix<TO>(du + x, ru, p.bitsOut, cw - x); storePix<TO>(dv + x, rv, p.bitsOut, cw - x);
    }
  }
}
template <class IX> static void fastI(const Model& m, const Planes& p, int siting, int y0, int y1) {
  if (p.bits == 8) p.bitsOut == 8 ? fastT<IX, uint8_t, uint8_t>(m, p, siting, y0, y1) : fastT<IX, uint8_t, uint16_t>(m, p, siting, y0, y1);
  else p.bitsOut == 8 ? fastT<IX, uint16_t, uint8_t>(m, p, siting, y0, y1) : fastT<IX, uint16_t, uint16_t>(m, p, siting, y0, y1);
}
void processFast(const Model& m, const Planes& p, int siting, int y0, int y1) { m.fast.wide ? fastI<uint32_t>(m, p, siting, y0, y1) : fastI<uint16_t>(m, p, siting, y0, y1); }
// ---------------------------------------------------------------- limiter
template <class T> static void toFloat(const T* s, float* d, int n, float sc, float of) {
  const __m256 S = _mm256_set1_ps(sc), O = _mm256_set1_ps(of); int x = 0;
  for (; x + 8 <= n; x += 8) {
    __m256i i = sizeof(T) == 2 ? _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s + x))) : _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(s + x)));
    _mm256_storeu_ps(d + x, _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), S, O));
  }
  for (; x < n; x++) d[x] = s[x] * sc + of;
  for (; x < n + 24; x++) d[x] = d[n - 1];
}
template <class T> static void fromInt(__m256i i, T* d, int n) {   // n = pixels left
  __m128i p = _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)); if (sizeof(T) == 1) p = _mm_packus_epi16(p, p);
  if (n >= 8) { if (sizeof(T) == 2) _mm_storeu_si128((__m128i*)d, p); else _mm_storel_epi64((__m128i*)d, p); }
  else { alignas(16) uint8_t t[16]; _mm_store_si128((__m128i*)t, p); memcpy(d, t, n * sizeof(T)); }
}
// largest and smallest of R-Y, G-Y, B-Y
struct Diff { __m256 rv, bu, gr, gb; Diff(const Matrix& m) : rv(_mm256_set1_ps(2 * (1 - m.kr))), bu(_mm256_set1_ps(2 * (1 - m.kb))), gr(_mm256_set1_ps(-m.kr / (1 - m.kr - m.kb))), gb(_mm256_set1_ps(-m.kb / (1 - m.kr - m.kb))) {}
  void operator()(__m256 u, __m256 v, __m256& mx, __m256& mn) const {
    __m256 r = _mm256_mul_ps(v, rv), b = _mm256_mul_ps(u, bu), g = _mm256_fmadd_ps(r, gr, _mm256_mul_ps(b, gb));
    mx = _mm256_max_ps(r, _mm256_max_ps(g, b)); mn = _mm256_min_ps(r, _mm256_min_ps(g, b)); } };

template <class T> static void limChromaT(const Matrix& out, const Planes& p, int siting, bool rgbClip, int y0, int y1) {
  const int w = p.w, cw = w / 2, vs = siting == C422 ? 0 : 1; const float k8 = (float)(1 << (p.bitsOut - 8)), ys = 1 / (219 * k8), cs = 1 / (224 * k8);
  std::vector<float> mem((size_t)(w + 64) * 6); float* B[6]; for (int i = 0; i < 6; i++) B[i] = mem.data() + (size_t)(w + 64) * i + 8;
  const Diff D(out); const __m256 one = _mm256_set1_ps(1), zero = _mm256_setzero_ps(), eps = _mm256_set1_ps(1e-9f), q = _mm256_set1_ps(.25f), h = _mm256_set1_ps(.5f);
  const __m256 CS = _mm256_set1_ps(224 * k8); const __m256i mid = _mm256_set1_epi32(128 << (p.bitsOut - 8));
  auto luma = [&](int y, float* d) { toFloat((const T*)(p.dst[0] + (ptrdiff_t)y * p.dstPitch[0]), d, w, ys, -16.f / 219); };
  for (int k = y0 >> vs; k < y1 >> vs; k++) {
    float* m = B[3];
    if (siting == C422) luma(k, m);
    else {
      luma(2 * k, B[0]); luma(2 * k + 1, B[1]); if (siting == TOPLEFT) luma(std::max(0, 2 * k - 1), B[2]);
      for (int x = 0; x < w; x += 8) {
        __m256 a = _mm256_loadu_ps(B[0] + x), b = _mm256_loadu_ps(B[1] + x);
        _mm256_storeu_ps(m + x, siting == LEFT ? _mm256_mul_ps(h, _mm256_add_ps(a, b)) : _mm256_fmadd_ps(a, h, _mm256_mul_ps(q, _mm256_add_ps(b, _mm256_loadu_ps(B[2] + x)))));
      }
      for (int x = w; x < w + 16; x++) m[x] = m[w - 1];
    }
    m[-1] = m[0];
    T *u = (T*)(p.dst[1] + (ptrdiff_t)k * p.dstPitch[1]), *v = (T*)(p.dst[2] + (ptrdiff_t)k * p.dstPitch[2]);
    toFloat(u, B[4], cw, cs, -128.f / 224); toFloat(v, B[5], cw, cs, -128.f / 224);
    for (int x = 0; x < cw; x += 8) {
      auto f = [&](const float* s) { return _mm256_fmadd_ps(_mm256_loadu_ps(s), h, _mm256_mul_ps(q, _mm256_add_ps(_mm256_loadu_ps(s - 1), _mm256_loadu_ps(s + 1)))); };
      __m256 y = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(f(m + 2 * x), f(m + 2 * x + 8), 0x88)), 0xD8));
      y = _mm256_min_ps(one, _mm256_max_ps(zero, y));
      __m256 U = _mm256_loadu_ps(B[4] + x), V = _mm256_loadu_ps(B[5] + x), mx, mn; D(U, V, mx, mn);
      __m256 hi = _mm256_sub_ps(one, y), lo = _mm256_sub_ps(zero, mn);
      if (!_mm256_movemask_ps(_mm256_or_ps(_mm256_cmp_ps(mx, hi, _CMP_GT_OQ), _mm256_cmp_ps(lo, y, _CMP_GT_OQ)))) continue;
      __m256 s = _mm256_min_ps(one, _mm256_min_ps(_mm256_div_ps(hi, _mm256_max_ps(mx, eps)), _mm256_div_ps(y, _mm256_max_ps(lo, eps))));
      if (rgbClip) {
        auto cl = [&](__m256 d) { return _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_add_ps(y, d))); };
        __m256 dr = _mm256_mul_ps(V, D.rv), db = _mm256_mul_ps(U, D.bu), r = cl(dr), b = cl(db), g = cl(_mm256_fmadd_ps(dr, D.gr, _mm256_mul_ps(db, D.gb)));
        __m256 y2 = _mm256_fmadd_ps(r, _mm256_set1_ps(out.kr), _mm256_fmadd_ps(b, _mm256_set1_ps(out.kb), _mm256_mul_ps(g, _mm256_set1_ps(1 - out.kr - out.kb))));
        __m256 ill = _mm256_cmp_ps(s, one, _CMP_LT_OQ);
        U = _mm256_blendv_ps(U, _mm256_div_ps(_mm256_sub_ps(b, y2), D.bu), ill); V = _mm256_blendv_ps(V, _mm256_div_ps(_mm256_sub_ps(r, y2), D.rv), ill);
      }
      __m256 K = rgbClip ? CS : _mm256_mul_ps(s, CS); __m256 keep = _mm256_cmp_ps(s, one, _CMP_GE_OQ);
      auto put = [&](__m256 c, T* d) {       // rounds towards neutral
        __m256i i = _mm256_blendv_epi8(_mm256_cvttps_epi32(_mm256_mul_ps(c, K)), _mm256_cvtps_epi32(_mm256_mul_ps(c, CS)), _mm256_castps_si256(keep));
        fromInt(_mm256_add_epi32(i, mid), d, cw - x); };
      put(U, u + x); put(V, v + x);
    }
  }
}
template <class T> static void limLumaT(const Matrix& out, const Planes& p, int siting, bool strict, int y0, int y1) {
  const int w = p.w, cw = w / 2, vs = siting == C422 ? 0 : 1, ch = p.h >> vs; const float k8 = (float)(1 << (p.bitsOut - 8)), cs = 1 / (224 * k8);
  std::vector<float> mem((size_t)(cw + 64) * 2); float *bu = mem.data(), *bv = bu + cw + 64;
  std::vector<float> t2((size_t)cw + 64); const Diff D(out);
  const __m256 h = _mm256_set1_ps(.5f), S = _mm256_set1_ps(219 * k8), O0 = _mm256_set1_ps(16 * k8 - 1e-2f), O1 = _mm256_set1_ps(235 * k8 + 1e-2f);
  const __m256i L0 = _mm256_set1_epi32((int)(16 * k8)), L1 = _mm256_set1_epi32((int)(235 * k8));
  for (int y = y0; y < y1; y++) {
    T* d = (T*)(p.dst[0] + (ptrdiff_t)y * p.dstPitch[0]);
    auto load = [&](int x) { int n = w - x; if (n >= 8) return sizeof(T) == 2 ? _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(d + x))) : _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(d + x)));
      alignas(32) int t[8]; for (int i = 0; i < 8; i++) t[i] = d[x + std::min(i, n - 1)]; return _mm256_load_si256((const __m256i*)t); };
    auto clip = [&](int x, __m256i lo, __m256i hi) {
      if (x >= w) return; __m256i a = load(x), b = _mm256_min_epi32(hi, _mm256_max_epi32(lo, a));
      if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(a, b)) != -1) fromInt(b, d + x, w - x); };
    if (!strict) { for (int x = 0; x < w; x += 8) clip(x, L0, L1); continue; }
    int k = y >> vs, k2 = siting == C422 ? k : siting == LEFT ? std::clamp((y & 1) ? k + 1 : k - 1, 0, ch - 1) : std::min((y & 1) ? k + 1 : k, ch - 1);
    const float wb = siting == C422 || k2 == k ? 0.f : siting == LEFT ? .25f : .5f;
    for (int pl = 1; pl < 3; pl++) {
      float* o = pl == 1 ? bu : bv; toFloat((const T*)(p.dst[pl] + (ptrdiff_t)k * p.dstPitch[pl]), o, cw, cs, -128.f / 224);
      if (wb > 0) { toFloat((const T*)(p.dst[pl] + (ptrdiff_t)k2 * p.dstPitch[pl]), t2.data(), cw, cs, -128.f / 224);
        const __m256 W = _mm256_set1_ps(wb); for (int x = 0; x < cw + 8; x += 8) { __m256 a = _mm256_loadu_ps(o + x); _mm256_storeu_ps(o + x, _mm256_fmadd_ps(W, _mm256_sub_ps(_mm256_loadu_ps(t2.data() + x), a), a)); } }
    }
    for (int x = 0; x < cw; x += 8) {
      __m256 U = _mm256_loadu_ps(bu + x), V = _mm256_loadu_ps(bv + x), U1 = _mm256_mul_ps(h, _mm256_add_ps(U, _mm256_loadu_ps(bu + x + 1))), V1 = _mm256_mul_ps(h, _mm256_add_ps(V, _mm256_loadu_ps(bv + x + 1)));
      __m256 m0, n0, m1, n1; D(U, V, m0, n0); D(U1, V1, m1, n1);
      auto lo = [&](__m256 n) { return _mm256_cvtps_epi32(_mm256_ceil_ps(_mm256_fnmadd_ps(n, S, O0))); };
      auto hi = [&](__m256 m) { return _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_fnmadd_ps(m, S, O1))); };
      __m256i a0 = lo(n0), a1 = lo(n1), b0 = hi(m0), b1 = hi(m1);
      __m256i al = _mm256_unpacklo_epi32(a0, a1), ah = _mm256_unpackhi_epi32(a0, a1), bl = _mm256_unpacklo_epi32(b0, b1), bh = _mm256_unpackhi_epi32(b0, b1);
      clip(2 * x, _mm256_permute2x128_si256(al, ah, 0x20), _mm256_permute2x128_si256(bl, bh, 0x20));
      clip(2 * x + 8, _mm256_permute2x128_si256(al, ah, 0x31), _mm256_permute2x128_si256(bl, bh, 0x31));
    }
  }
}
void limitChroma(const Matrix& out, const Planes& p, int siting, bool rgbClip, int y0, int y1) { p.bitsOut == 8 ? limChromaT<uint8_t>(out, p, siting, rgbClip, y0, y1) : limChromaT<uint16_t>(out, p, siting, rgbClip, y0, y1); }
void limitLuma(const Matrix& out, const Planes& p, int siting, bool strict, int y0, int y1) { p.bitsOut == 8 ? limLumaT<uint8_t>(out, p, siting, strict, y0, y1) : limLumaT<uint16_t>(out, p, siting, strict, y0, y1); }
}
