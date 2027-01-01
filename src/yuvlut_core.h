// YUV-native LUT engine: 1D luma curves + small residual 3D LUTs on warped axes, evaluated directly on 4:2:0 and 4:2:2.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <functional>

namespace yl {

struct Cube { int n = 0; std::vector<float> v; float dmin[3] = {0,0,0}, dmax[3] = {1,1,1}; }; // RGBx, red fastest
bool loadCube(const char* path, Cube& c, std::string& err);
Cube resampleCube(const Cube& c, int n);

struct Matrix { float kr, kb; };                 // full-range RGB <-> normalised YUV
bool matrixFromName(const std::string& s, Matrix& m);

// y 0..1, u/v -0.5..0.5 (normalised limited range)
void evalReference(const Cube& c, const Matrix& in, const Matrix& out, const float* yuv, float* res);

enum : int { F_CURVE = 1, F_LUMALIN = 2, F_CHROMAMAT = 4, F_LSQ = 8, F_WARP = 16, F_CONSTMAT = 32,
  F_SHARED = 64,                  // one set of axes for luma and chroma (needs equal grids)
  F_LEGALNODES = 128,             // clip the grid nodes to legal RGB: with F_SHARED and without curve and matrix every result is legal
  F_FAST = 1 | 4 | 8 | 16 | 32, F_DEFAULT = F_FAST };

struct FitParams {
  int nyL = 33, ncL = 17;       // luma residual grid:   Y nodes, U/V nodes
  int nyC = 33, ncC = 17;       // chroma residual grid: Y nodes, U/V nodes
  int flags = F_DEFAULT;
  int bits = 10;                // bit depth of the input codes
  int samples = 1500000;
  float adapt = 0.7f;           // share of the axis density that follows curvature (0 = uniform)
  float oogWeight = 0.5f, oogFalloff = 20.f; // weight of out-of-gamut codes (RGB outside 0..1)
  float legalWeight = 0; int legalIters = 6; // > 0: penalty for results outside RGB 0..1, refined in this many rounds
};

struct Grid {
  int ny = 0, nc = 0;
  std::vector<float> py, pu, pv;      // fine code -> grid position
  std::vector<uint8_t> bad;           // per cell: 1 = needs the cube itself (markExact): too far off, or next to such a cell
  std::vector<float> w;               // per cell 8 corners: share of the cube, 1 at the corners of cells that are too far off
  std::vector<float> cells;           // per cell 8 corners (per channel): order y u v, v fastest
};

// 16-bit integer version of a model (no luma-dependent matrix, at most 65 nodes per axis)
struct Fast {
  bool ok = false, wide = false;      // wide: more than 65535 cells, 32-bit cell index
  std::vector<int16_t> wL, wC;        // Grid::w, 16383 = 1
  std::vector<uint32_t> ly;           // fine luma -> curve (16-bit code) | position Q6.10 << 16
  std::vector<uint16_t> lu, lv;       // input chroma code (fine) -> position Q6.10 on the luma grid
  std::vector<uint16_t> cy, cu, cv;   // same for the chroma grid
  std::vector<uint32_t> cofs;         // fine luma -> neutral U | neutral V << 16 (16-bit codes)
  std::vector<int16_t> cellsL, cellsC; // 8 corners; 8 corners U + 8 corners V
  int shL = 0, shC = 0; int16_t mat[4] = {};
};

struct RgbPath { Cube cube; Matrix in, out; int fineBits = 13, bits = 10; };
struct Model {
  bool exact = false; RgbPath rgb;    // set by markExact
  Fast fast; Matrix out = {0, 0};
  int bits = 10, fineBits = 13;
  Grid L, C;
  std::vector<float> lum;             // fine code -> {curve, a, b, 0}
  std::vector<float> chr;             // fine code -> {ou, uu, uv, 0, ov, vu, vv, 0}
  double fitSeconds = 0;
  size_t bytes() const { return (L.cells.size() + C.cells.size()) * sizeof(float); }
};

struct Planes { const uint8_t* src[3]; int srcPitch[3]; uint8_t* dst[3]; int dstPitch[3]; int w, h; int bits, bitsOut; };
enum Siting { LEFT = 0, TOPLEFT = 1, C422 = 2 }; // 4:2:0 left, 4:2:0 top-left, 4:2:2 (left)
void buildFast(Model& m);
void processFast(const Model& m, const Planes& p, int siting, int y0, int y1);
// Output limiter, in place on dst, each stage over the whole frame before the next one.
// limitChroma: desaturates until chroma is legal RGB with the luma averaged at its position (what the RGB path guarantees).
// limitLuma: strict = moves luma until every pixel is legal RGB with bilinearly scaled chroma (needs limitChroma first), else only 0..1.
// rgbClip: chroma of the colour clipped in RGB instead; that colour has another luma, so limitLuma(strict) has to follow.
void limitChroma(const Matrix& out, const Planes& p, int siting, bool rgbClip, int y0, int y1);
void limitLuma(const Matrix& out, const Planes& p, int siting, bool strict, int y0, int y1);
// Marks the cells whose result is more than tol (10 bit codes) off somewhere. Pixels in them are computed from the cube, the cells around
// them fade between table and cube, so that no step appears at the border. Same place, same
// chroma position, so nothing is resampled. Call after fit.
void markExact(Model& m, const Cube& c, const Matrix& in, float tol);
void fit(const Cube& c, const Matrix& in, const Matrix& out, const FitParams& p, Model& m);

// kernels on rows of fine codes, output normalised
void lumaRow(const Model& m, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* y, int n);
void chromaRow(const Model& m, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* u, float* v, int n);

void rgbRow(const RgbPath& r, const uint16_t* fy, const uint16_t* fu, const uint16_t* fv, float* y, float* u, float* v, int n);

// rows [y0,y1) of luma, both even for 4:2:0. chromaTaps: 1 = mean luma, 2 = mean +- sigma
void processFrame(const Model& m, const Planes& p, int siting, int chromaTaps, int y0, int y1);
void processRgb(const RgbPath& r, const Planes& p, int siting, int y0, int y1);

void parallelFor(int n, int threads, const std::function<void(int)>& f);
}
