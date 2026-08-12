#include "../include/scoring.h"
#include <cmath>
#include <algorithm>

namespace {
    struct Point {
        double x;
        double y;
    };

    double distance(const Point& p1, const Point& p2) {
        double dx = p1.x - p2.x;
        double dy = p1.y - p2.y;
        return std::sqrt(dx * dx + dy * dy);
    }
}

extern "C" {

EXPORT_API double calculate_orthogonality(const double* corners) {
    if (!corners) return 0.0;

    Point pts[4] = {
        {corners[0], corners[1]},
        {corners[2], corners[3]},
        {corners[4], corners[5]},
        {corners[6], corners[7]}
    };

    double total_dev = 0.0;
    const double PI = 3.14159265358979323846;

    for (int i = 0; i < 4; ++i) {
        Point p0 = pts[(i + 3) % 4];
        Point p1 = pts[i];
        Point p2 = pts[(i + 1) % 4];

        Point v1 = {p0.x - p1.x, p0.y - p1.y};
        Point v2 = {p2.x - p1.x, p2.y - p1.y};

        double len1 = std::sqrt(v1.x * v1.x + v1.y * v1.y);
        double len2 = std::sqrt(v2.x * v2.x + v2.y * v2.y);

        if (len1 < 1e-6 || len2 < 1e-6) return 0.0;

        double dot = v1.x * v2.x + v1.y * v2.y;
        double cos_angle = std::max(-1.0, std::min(1.0, dot / (len1 * len2)));
        double angle_deg = std::acos(cos_angle) * (180.0 / PI);

        total_dev += std::abs(angle_deg - 90.0);
    }

    double mean_dev = total_dev / 4.0;
    return std::max(0.0, 1.0 - (mean_dev / 45.0));
}

EXPORT_API double calculate_candidate_score(
    const double* corners,
    double contour_area,
    double img_width,
    double img_height,
    double ideal_aspect_ratio
) {
    if (!corners || img_width <= 0 || img_height <= 0 || contour_area <= 0) {
        return 0.0;
    }

    Point pts[4] = {
        {corners[0], corners[1]},
        {corners[2], corners[3]},
        {corners[4], corners[5]},
        {corners[6], corners[7]}
    };

    // 1. Calculate side lengths and bounding box area
    double w1 = distance(pts[0], pts[1]);
    double w2 = distance(pts[3], pts[2]);
    double h1 = distance(pts[0], pts[3]);
    double h2 = distance(pts[1], pts[2]);

    double avg_width = (w1 + w2) / 2.0;
    double avg_height = (h1 + h2) / 2.0;

    if (avg_width <= 0 || avg_height <= 0) return 0.0;

    // Aspect ratio (width / height or height / width)
    double current_aspect = std::max(avg_width, avg_height) / std::min(avg_width, avg_height);
    double aspect_diff = std::abs(current_aspect - ideal_aspect_ratio);
    double aspect_score = std::max(0.0, 1.0 - (aspect_diff / ideal_aspect_ratio));

    // 2. Rectangularity score (contour_area vs quad area)
    double quad_area = avg_width * avg_height;
    double rectangularity = (quad_area > 0) ? std::min(1.0, contour_area / quad_area) : 0.0;

    // 3. Orthogonality score
    double ortho_score = calculate_orthogonality(corners);

    // 4. Relative Area Score
    double frame_area = img_width * img_height;
    double relative_area = contour_area / frame_area;
    double area_score = 0.0;
    if (relative_area >= 0.05 && relative_area <= 0.95) {
        area_score = 1.0 - std::abs(relative_area - 0.35); // peak score around 35% frame area
    }

    // Weighted composite candidate score
    double total_score = (0.35 * aspect_score) +
                         (0.30 * ortho_score) +
                         (0.20 * rectangularity) +
                         (0.15 * area_score);

    return std::max(0.0, std::min(1.0, total_score));
}

}
