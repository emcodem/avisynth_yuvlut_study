# Cube() (RGB, vscube.dll)  against  YuvLut() (directly on 4:2:0 / 4:2:2): picture, waveform, vectorscope and a detail view.
# Open in AvsPmod (64 bit) and press F5.

# Needs vscube, avsresize, avslavfi with LavfiScope.avsi (https://github.com/emcodem/avisynth_libavfilter) and a source plugin.
# Their paths and your video: copy local.avsi.example to local.avsi and fill it in.
Import(ScriptDir() + "local.avsi")

##################  settings  ##################
file = my_file                          # HLG, PQ or BT.709; 4:2:0 or 4:2:2
lut  = "HLG_BT2020_to_Linear_BT709"     # must fit the file, names: see CC_Lut below
                                        # HLG: HLG_BT2020_to_Linear_BT709, HLG_to_PQ
                                        # PQ:  PQ_to_BT709_v1, PQ_to_HLG, BT2100_HDR_PQ_to_BT2020_SDR
                                        # 709: BT709_to_HLG, BT709_to_PQ, BT709_to_BT2020
view = "side"                           # side: next to each other
                                        # flip: one after the other, frame by frame (arrow keys)
                                        # diff: the difference, times diff_gain, grey = equal
diff_gain   = 16
detail_x    = 1700                      # top left corner of the detail view, in pixels of the source
detail_y    = 1000
detail_zoom = 2                         # 1, 2 or 4
scope_type  = "volts"                   # volts or nits
threads     = 8
################################################

yuvlut_dir = ScriptDir() + "..\"
lut_dir    = yuvlut_dir + "third_party\LinearTransformation\"

LoadPlugin(yuvlut_dir + "build\YuvLut.dll")
LoadPlugin(vscube_dll)
LoadPlugin(avsresize_dll)
LoadPlugin(avslavfi_dll)
Import(lavfiscope_avsi)

if (LCase(RightStr(file, 4)) == ".mxf") {
    LoadPlugin(mxfsource_dll)
    src = MxfSource(file)
} else {
    LoadPlugin(lsmash_dll)
    src = LSMASHVideoSource(file)
}
src = src.KillAudio()

p   = CC_Lut(lut)                       # matrix in, matrix out, transfer out, primaries out
src = src.propSet("_Matrix", p[0] == "709" ? 1 : 9).propSet("_ColorRange", 1)
cube_file = lut_dir + lut + ".cube"

a = CC_Cube(src, cube_file, p[0], p[1]).CC_Tag(p)
b = src.YuvLut(cube_file, matrix_out=p[1]).CC_Tag(p)

if (view == "diff") {
    Expr(a, b, "y x - " + String(diff_gain) + " * range_half +")
    ConvertBits(8).Text("YuvLut - Cube, x" + String(diff_gain) + ", " + lut, x=16, y=16, size=48)
} else {
    va = a.CC_Screen("Cube (RGB)  " + lut, detail_x, detail_y, detail_zoom, scope_type)
    vb = b.CC_Screen("YuvLut  " + lut, detail_x, detail_y, detail_zoom, scope_type)
    view == "flip" ? Interleave(va, vb) : StackHorizontal(va.AddBorders(0, 0, 8, 0, $404040), vb)
}
Prefetch(threads)


# the way of FranceBB's LinearTransformation (16 bit RGB, tetrahedral), with avsresize for exact chroma positions
function CC_Cube(clip c, string cube, string min, string mout)
{
    mi  = min  == "2020" ? "2020ncl" : min
    mo  = mout == "2020" ? "2020ncl" : mout
    loc = c.Is420 && LS_Prop(c, "_ChromaLocation", 0) == 2 ? "top_left" : "left"
    # transfer and primaries stay as they are in both steps, only the matrix and the range change
    r = c.z_ConvertFormat(pixel_type="RGBP16", colorspace_op=mi + ":709:709:l=>rgb:709:709:f", chromaloc_op=loc + "=>" + loc)
    return r.Cube(cube).z_ConvertFormat(pixel_type=c.PixelType, colorspace_op="rgb:709:709:f=>" + mo + ":709:709:l", chromaloc_op=loc + "=>" + loc)
}

# both results get the same tags, the scope picks its scale from them
function CC_Tag(clip c, val p)
{
    return c.propSet("_Matrix", p[1] == "709" ? 1 : 9).propSet("_ColorRange", 1).propSet("_Transfer", p[2]).propSet("_Primaries", p[3])
}

# LavfiScope with a detail view in the place of the audio meters
function CC_Screen(clip c, string title, int x, int y, int zoom, string type)
{
    Assert(zoom == 1 || zoom == 2 || zoom == 4, "detail_zoom must be 1, 2 or 4")
    w = 768 / zoom
    h = 456 / zoom / 2 * 2
    x = Min(Max(x, 0), c.Width - w) / 2 * 2
    y = Min(Max(y, 0), c.Height - h) / 2 * 2
    d = c.Crop(x, y, w, h).LS_Run("scale=out_color_matrix=bt709:out_range=tv").PointResize(w * zoom, h * zoom)
    s = c.LavfiScope(type=type, threads=0)
    s = s.Overlay(d, x=706, y=422)
    return s.Text(title, x=8, y=4, size=24, text_color=$FFFFFF, halo_color=$000000)
        \   .Text("detail " + String(zoom) + ":1 at " + String(x) + "," + String(y), x=712, y=426, size=16, text_color=$FFFFFF, halo_color=$000000)
}

# what goes in and what comes out; numbers as in ITU-T H.273: transfer 1 = 709, 14 = 2020 SDR, 16 = PQ, 18 = HLG; primaries 1 = 709, 9 = 2020
function CC_Lut(string n)
{
    return n == "HLG_BT2020_to_Linear_BT709"  ? ["2020", "709", 1, 1]
      \  : n == "HLG_to_PQ"                   ? ["2020", "2020", 16, 9]
      \  : n == "PQ_to_BT709_v1"              ? ["2020", "709", 1, 1]
      \  : n == "PQ_to_HLG"                   ? ["2020", "2020", 18, 9]
      \  : n == "BT2100_HDR_PQ_to_BT2020_SDR" ? ["2020", "2020", 14, 9]
      \  : n == "BT709_to_HLG"                ? ["709", "2020", 18, 9]
      \  : n == "BT709_to_PQ"                 ? ["709", "2020", 16, 9]
      \  : n == "BT709_to_BT2020"             ? ["709", "2020", 14, 9]
      \  : Assert(false, "CC_Lut: add " + n + " to the table in the script")
}
