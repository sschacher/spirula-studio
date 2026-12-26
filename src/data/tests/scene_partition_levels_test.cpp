// scene_partition_levels_test -- --method levels on a synthetic two-storey
// house: floor detection, stair rings, up-axis / ROI crop, and JSON.

#include "data/DatasetParser.h"
#include "data/Json.h"
#include "data/Region.h"
#include "data/ScenePartition.h"
#include "data/SparseEdit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) g_failures++;
}

void add_camera(ParsedDataset& d, spirula::SparseStats& tracks, float x, float y, float z,
                const std::string& name) {
    d.camera_models.push_back(0);
    d.camera_distortions.push_back(0);
    d.image_filenames.push_back("/nowhere/" + name);
    d.widths.push_back(500);
    d.heights.push_back(500);
    const float m[12] = {1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z};
    d.c2w.insert(d.c2w.end(), m, m + 12);
    const float k[4] = {500, 500, 250, 250};
    d.intrins.insert(d.intrins.end(), k, k + 4);
    for (int j = 0; j < 8; j++) d.dist_coeffs.push_back(0.0f);
    d.train_indices.push_back((int32_t)d.num_cameras);
    d.num_cameras++;
    tracks.image_names.push_back(name);
}

void add_point(ParsedDataset& d, const double q[3]) {
    d.points.xyz.insert(d.points.xyz.end(), {q[0], q[1], q[2]});
    d.points.rgb.insert(d.points.rgb.end(), {128, 128, 128});
}

bool in_ring(const spirula::ScenePartition& p, int part, int32_t cam) {
    if (part < 0 || part >= p.num_parts) return false;
    const auto& r = p.ring[(size_t)part];
    return std::find(r.begin(), r.end(), cam) != r.end();
}

struct House {
    ParsedDataset ds;
    spirula::SparseStats tracks;
    std::vector<int32_t> floor0, floor1, stair, exterior, landing;
};

House make_house(bool with_landing) {
    House h;
    h.ds.gauge_oriented = true;
    h.ds.gauge_metric = true;
    h.tracks.track_beg.push_back(0);
    int n = 0;
    for (int iy = 0; iy < 4; iy++)
        for (int ix = 0; ix < 5; ix++) {
            add_camera(h.ds, h.tracks, (float)ix * 2.f, (float)iy * 2.f, 1.50f + 0.02f * (float)((ix + iy) % 3),
                       "f0_" + std::to_string(n++) + ".jpg");
            h.floor0.push_back((int32_t)h.ds.num_cameras - 1);
        }
    n = 0;
    for (int iy = 0; iy < 4; iy++)
        for (int ix = 0; ix < 5; ix++) {
            add_camera(h.ds, h.tracks, (float)ix * 2.f, (float)iy * 2.f, 4.40f + 0.02f * (float)((ix + iy) % 3),
                       "f1_" + std::to_string(n++) + ".jpg");
            h.floor1.push_back((int32_t)h.ds.num_cameras - 1);
        }
    const float sz[] = {2.20f, 2.40f, 2.60f, 2.80f, 3.10f, 3.30f, 3.50f, 3.70f};
    for (int i = 0; i < 8; i++) {
        add_camera(h.ds, h.tracks, 4.0f, 3.0f, sz[i], "st_" + std::to_string(i) + ".jpg");
        h.stair.push_back((int32_t)h.ds.num_cameras - 1);
    }
    for (int i = 0; i < 6; i++) {
        const float a = (float)i * 1.04719755f;
        add_camera(h.ds, h.tracks, 12.0f * std::cos(a), 12.0f * std::sin(a), 1.50f,
                   "ex_" + std::to_string(i) + ".jpg");
        h.exterior.push_back((int32_t)h.ds.num_cameras - 1);
    }
    if (with_landing) {
        for (int i = 0; i < 12; i++) {
            add_camera(h.ds, h.tracks, 1.0f + 0.15f * (float)(i % 4), 1.0f + 0.15f * (float)(i / 4), 2.80f,
                       "ld_" + std::to_string(i) + ".jpg");
            h.landing.push_back((int32_t)h.ds.num_cameras - 1);
        }
    }

    auto observe = [&](float px, float py, float pz) {
        for (int32_t c = 0; c < (int32_t)h.ds.num_cameras; c++) {
            const float* M = &h.ds.c2w[(size_t)c * 12];
            const float cx = M[3], cy = M[7], cz = M[11];
            const float dx = cx - px, dy = cy - py;
            const bool nearby = dx * dx + dy * dy < 25.0f;
            if (cz < 2.0f && pz < 1.2f && nearby) h.tracks.track_image.push_back(c);
            else if (cz > 3.8f && pz > 2.2f && nearby) h.tracks.track_image.push_back(c);
            else if (cz > 2.0f && cz < 3.9f && std::fabs(cz - pz) < 1.2f && nearby)
                h.tracks.track_image.push_back(c);
        }
    };
    for (int iy = 0; iy < 8; iy++)
        for (int ix = 0; ix < 10; ix++) {
            const double q0[3] = {ix * 0.9, iy * 0.9, 0.05};
            add_point(h.ds, q0);
            observe((float)q0[0], (float)q0[1], (float)q0[2]);
            h.tracks.track_beg.push_back((int64_t)h.tracks.track_image.size());
            h.tracks.error.push_back(0.5f);
            const double q1[3] = {ix * 0.9, iy * 0.9, 2.95};
            add_point(h.ds, q1);
            observe((float)q1[0], (float)q1[1], (float)q1[2]);
            h.tracks.track_beg.push_back((int64_t)h.tracks.track_image.size());
            h.tracks.error.push_back(0.5f);
        }
    for (int i = 0; i < 16; i++) {
        const double q[3] = {4.0, 3.0, 1.6 + 0.16 * i};
        add_point(h.ds, q);
        observe((float)q[0], (float)q[1], (float)q[2]);
        h.tracks.track_beg.push_back((int64_t)h.tracks.track_image.size());
        h.tracks.error.push_back(0.5f);
    }
    return h;
}

void rotate_x(ParsedDataset& d, float deg) {
    const float t = deg * (3.14159265f / 180.f);
    const float c = std::cos(t), s = std::sin(t);
    const float R[9] = {1, 0, 0, 0, c, -s, 0, s, c};
    auto apply = [&](float& x, float& y, float& z) {
        const float nx = R[0] * x + R[1] * y + R[2] * z;
        const float ny = R[3] * x + R[4] * y + R[5] * z;
        const float nz = R[6] * x + R[7] * y + R[8] * z;
        x = nx;
        y = ny;
        z = nz;
    };
    for (int64_t i = 0; i < d.num_cameras; i++) {
        float* M = &d.c2w[(size_t)i * 12];
        for (int col = 0; col < 4; col++) apply(M[col], M[4 + col], M[8 + col]);
    }
    for (int64_t i = 0; i < d.points.num(); i++) {
        float x = (float)d.points.xyz[(size_t)i * 3], y = (float)d.points.xyz[(size_t)i * 3 + 1],
              z = (float)d.points.xyz[(size_t)i * 3 + 2];
        apply(x, y, z);
        d.points.xyz[(size_t)i * 3] = x;
        d.points.xyz[(size_t)i * 3 + 1] = y;
        d.points.xyz[(size_t)i * 3 + 2] = z;
    }
    // R_align = R^T, so row 2 is R*(0,0,1).
    d.normalized_rotation = {1, 0, 0, 0, c, s, 0, -s, c};
}

bool labels_match(const spirula::ScenePartition& a, const spirula::ScenePartition& b) {
    return a.num_parts == b.num_parts && a.frame_label == b.frame_label;
}

House make_flat() {
    House h;
    h.ds.gauge_oriented = true;
    h.ds.gauge_metric = true;
    h.tracks.track_beg.push_back(0);
    for (int i = 0; i < 12; i++) {
        add_camera(h.ds, h.tracks, (float)i, 0, 1.5f, "flat_" + std::to_string(i) + ".jpg");
        const double q[3] = {(double)i, 0.0, 0.0};
        add_point(h.ds, q);
        h.tracks.track_image.push_back(i);
        if (i > 0) h.tracks.track_image.push_back(i - 1);
        h.tracks.track_beg.push_back((int64_t)h.tracks.track_image.size());
        h.tracks.error.push_back(0.5f);
    }
    return h;
}

}  // namespace

int main() {
    using namespace spirula;
    check(partition_up_spec_ok("auto") && partition_up_spec_ok("z") && partition_up_spec_ok("cameras") &&
              partition_up_spec_ok("0,1,0") && partition_up_spec_ok("0.1, 0.2, 0.3") &&
              !partition_up_spec_ok("up") && !partition_up_spec_ok("0,0,0") && !partition_up_spec_ok(""),
          "up spec parser");

    const House house = make_house(false);
    PartitionOptions opt;
    opt.method = PartitionMethod::Levels;
    opt.ring_min_points = 1;
    Covisibility cov = build_covisibility(house.ds, &house.tracks, opt);
    ScenePartition p = partition_scene(house.ds, cov, opt);
    check(p.num_parts == 2, "auto levels finds two floors");
    check(p.levels.up_source == "gauge", "gauged dataset uses +Z");
    bool low_is_0 = true;
    for (int32_t c : house.floor0) low_is_0 &= p.frame_label[(size_t)c] == 0;
    bool high_is_1 = true;
    for (int32_t c : house.floor1) high_is_1 &= p.frame_label[(size_t)c] == 1;
    check(low_is_0 && high_is_1, "part 0 is the lower floor");
    bool ext0 = true;
    for (int32_t c : house.exterior) ext0 &= p.frame_label[(size_t)c] == 0;
    check(ext0, "exterior cameras join floor 0");
    bool stairs_ok = !house.stair.empty();
    int stair_marked = 0;
    for (int32_t c : house.stair) {
        if (!p.levels.stair[(size_t)c]) continue;
        stair_marked++;
        const int32_t lab = p.frame_label[(size_t)c];
        const int other = lab == 0 ? 1 : 0;
        stairs_ok &= lab == 0 || lab == 1;
        stairs_ok &= in_ring(p, other, c);
        stairs_ok &= !in_ring(p, lab, c);
    }
    check(stairs_ok && stair_marked >= 6, "stair-band cameras sit in the other floor's ring (" +
                                              std::to_string(stair_marked) + " marked)");

    opt.stair_overlap = 0.25f;
    const ScenePartition narrow = partition_scene(house.ds, cov, opt);
    opt.stair_overlap = 1.50f;
    const ScenePartition wide = partition_scene(house.ds, cov, opt);
    bool grown = narrow.num_parts == 2 && wide.num_parts == 2;
    for (int k = 0; k < 2; k++)
        for (int32_t c : narrow.ring[(size_t)k])
            grown &= in_ring(wide, k, c);
    check(grown, "increasing --stair-overlap never shrinks rings");
    {
        PartitionOptions vo = opt;
        vo.method = PartitionMethod::Voronoi;
        vo.parts = 2;
        const Covisibility fast = build_covisibility(house.ds, &house.tracks, vo);
        check(!fast.camera_graph_built, "Voronoi covisibility omits the camera graph");
        const ScenePartition from_fast = partition_scene(house.ds, fast, opt);
        check(from_fast.num_parts == 2 && from_fast.frame_label == p.frame_label,
              "levels accepts a graph-free covisibility");
    }

    opt.stair_overlap = 0.75f;
    opt.parts = 2;
    const ScenePartition forced2 = partition_scene(house.ds, cov, opt);
    check(forced2.num_parts == 2 && forced2.frame_label == p.frame_label, "--parts 2 keeps the two floors");
    opt.parts = 3;
    bool threw_parts = false;
    try {
        partition_scene(house.ds, cov, opt);
    } catch (const std::runtime_error& e) {
        threw_parts = std::string(e.what()).find("fewer than --parts") != std::string::npos;
    }
    check(threw_parts, "--parts above the detected count is refused");
    opt.parts = 0;

    const House landed = make_house(true);
    Covisibility lcov = build_covisibility(landed.ds, &landed.tracks, opt);
    const ScenePartition lp = partition_scene(landed.ds, lcov, opt);
    check(lp.num_parts == 2, "a 1.3 m landing still yields two floors");

    const House flat = make_flat();
    Covisibility fcov = build_covisibility(flat.ds, &flat.tracks, opt);
    const ScenePartition one = partition_scene(flat.ds, fcov, opt);
    check(one.num_parts == 1, "a single storey is one part");
    opt.parts = 2;
    bool threw_flat = false;
    try {
        partition_scene(flat.ds, fcov, opt);
    } catch (const std::runtime_error&) {
        threw_flat = true;
    }
    check(threw_flat, "--parts 2 on one floor is refused");
    opt.parts = 0;

    House tilted = house;
    rotate_x(tilted.ds, 30.f);
    tilted.ds.gauge_oriented = false;
    Covisibility tcov = build_covisibility(tilted.ds, &tilted.tracks, opt);
    const ScenePartition restored = partition_scene(tilted.ds, tcov, opt);
    check(labels_match(restored, p) && restored.levels.up_source == "cameras",
          "tilted + normalized_rotation matches the upright labels");
    House gauged = tilted;
    gauged.ds.gauge_oriented = true;
    Covisibility gcov = build_covisibility(gauged.ds, &gauged.tracks, opt);
    const ScenePartition gauge_wins = partition_scene(gauged.ds, gcov, opt);
    check(!labels_match(gauge_wins, p) && gauge_wins.levels.up_source == "gauge",
          "gauge_oriented +Z on a tilted copy differs");
    char up_xyz[64];
    std::snprintf(up_xyz, sizeof up_xyz, "%g,%g,%g", (double)tilted.ds.normalized_rotation[6],
                  (double)tilted.ds.normalized_rotation[7], (double)tilted.ds.normalized_rotation[8]);
    opt.level_up = up_xyz;
    const ScenePartition explicit_up = partition_scene(tilted.ds, tcov, opt);
    check(labels_match(explicit_up, p) && explicit_up.levels.up_source == "explicit",
          "explicit --up restores the upright labels");
    opt.level_up = "auto";

    std::vector<uint8_t> keep((size_t)tilted.ds.num_cameras, 1);
    ParsedDataset kept;
    keep_frames(tilted.ds, keep, kept);
    check(kept.normalized_rotation == tilted.ds.normalized_rotation &&
              kept.gauge_oriented == tilted.ds.gauge_oriented &&
              kept.gauge_metric == tilted.ds.gauge_metric,
          "keep_frames copies the up-axis gauge");
    BoxRegion box;
    box.half[0] = box.half[1] = box.half[2] = 50;
    const RegionCrop crop = crop_to_region(tilted.ds, &tilted.tracks, box, opt);
    check(crop.ds.normalized_rotation == tilted.ds.normalized_rotation &&
              crop.ds.gauge_oriented == tilted.ds.gauge_oriented &&
              crop.ds.gauge_metric == tilted.ds.gauge_metric,
          "crop_to_region keeps the up-axis gauge");
    const ScenePartition cropped = uncrop_partition(partition_scene(crop.ds, crop.cov, opt), tilted.ds, crop);
    bool crop_labels = cropped.num_parts == 2;
    int n_core = 0;
    for (size_t i = 0; i < cropped.frame_label.size(); i++) {
        if (cropped.frame_label[i] < 0) continue;
        n_core++;
        crop_labels &= cropped.frame_label[i] == p.frame_label[i];
    }
    check(crop_labels && n_core >= (int)(house.floor0.size() + house.floor1.size()),
          "levels through a whole-scene ROI still finds two floors");

    const fs::path tmp = fs::temp_directory_path() / "spirula_levels_partition.json";
    write_partition(p, tmp.string(), "synthetic");
    const ScenePartition back = read_partition(tmp.string());
    check(back.options.method == PartitionMethod::Levels && back.options.level_min_gap == 2.0f &&
              back.options.stair_overlap == 0.75f && back.options.level_up == "auto" &&
              back.frame_label == p.frame_label && back.ring == p.ring,
          "levels options and labels round-trip");
    for (int k = 0; k < p.num_parts; k++) {
        ParsedDataset part = house.ds;
        PartitionApplied a;
        check(apply_partition(part, back, k, a) && a.missing == 0 &&
                  a.frames_after == (int64_t)back.frames_of(k).size(),
              "apply_partition part " + std::to_string(k) + " keeps core+ring");
    }
    fs::remove(tmp);
    fs::remove(fs::path(tmp).replace_extension(".bin"));

    PartitionOptions vg;
    vg.method = PartitionMethod::ViewGraph;
    vg.parts = 2;
    const ScenePartition view = partition_scene(house.ds, build_covisibility(house.ds, &house.tracks, vg), vg);
    const fs::path vjson = fs::temp_directory_path() / "spirula_levels_viewgraph.json";
    write_partition(view, vjson.string(), "synthetic");
    std::ifstream in(vjson);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(text.find("\"method\": \"viewgraph\"") != std::string::npos &&
              text.find("level_min_gap") == std::string::npos &&
              text.find("stair_overlap") == std::string::npos,
          "viewgraph JSON omits levels keys");
    fs::remove(vjson);
    fs::remove(fs::path(vjson).replace_extension(".bin"));

    std::printf("%d failures\n", g_failures);
    return g_failures ? 1 : 0;
}
