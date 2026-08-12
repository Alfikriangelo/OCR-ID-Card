#ifndef SCORING_H
#define SCORING_H

#ifdef _WIN32
  #define EXPORT_API __declspec(dllexport)
#else
  #define EXPORT_API __attribute__((visibility("default")))
#endif

extern "C" {

/**
 * Calculate geometric candidate score for a 4-corner document quad.
 * 
 * @param corners Array of 8 doubles: [x0, y0, x1, y1, x2, y2, x3, y3]
 * @param contour_area Area of contour approximation
 * @param img_width Width of frame image
 * @param img_height Height of frame image
 * @param ideal_aspect_ratio Target aspect ratio (e.g. 1.6 for business card)
 * @return Candidate confidence score between 0.0 and 1.0
 */
EXPORT_API double calculate_candidate_score(
    const double* corners,
    double contour_area,
    double img_width,
    double img_height,
    double ideal_aspect_ratio
);

/**
 * Calculate quad orthogonality score (0.0 to 1.0).
 */
EXPORT_API double calculate_orthogonality(const double* corners);

}

#endif // SCORING_H
