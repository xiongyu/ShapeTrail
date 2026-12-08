#pragma once
#include <shapetrail/export.hpp>
#include <opencv2/core.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace shapetrail {
// Diagnostic positions use processingSize() coordinates; times are seconds.
struct GateEvidence {
    std::optional<::cv::Point2f> trustedAnchorPoint;
    std::optional<double> trustedAnchorAt,trustedAnchorAge;
    std::optional<double> distance,limit,maxSpeed,slack,budgetSeconds;
    std::optional<bool> passed;
    std::optional<double> motionNearestParticleDistance;
    std::string candidateReason;
};
struct TrackingResult {
    std::string state="SEARCHING",reason;
    // point and box use original input-image pixels; a prediction is not a new measurement.
    std::optional<::cv::Point2f> point;
    std::optional<::cv::Rect> box;
    double confidence=0,backgroundError=0,strength=0;
    bool transparent=false,recovering=false;
    GateEvidence gate;
    bool observed()const{return point && (state=="LOCKED" || state=="TRACKING");}
};
// Three independent unknown-pixel masks, each CV_8UC1 at processingSize().
// Nonzero excludes a pixel; an empty mask excludes none. No overlay-color rules are built in.
struct FrameMasks {
    ::cv::Mat observation;    // Pixels excluded from observation candidates.
    ::cv::Mat background;     // Pixels excluded from registration and background learning.
    ::cv::Mat initialization; // Pixels excluded from white-entity initialization and observation.
};
class SHAPETRAIL_EXPORT Tracker {
public:
    // region uses input-image coordinates. Center mode also enables geometric background models.
    explicit Tracker(::cv::Rect region,bool initialCenterLock=true);
    ~Tracker();
    Tracker(Tracker&&)noexcept;
    Tracker& operator=(Tracker&&)noexcept;
    Tracker(const Tracker&)=delete;
    Tracker& operator=(const Tracker&)=delete;
    ::cv::Size processingSize()const noexcept;
    void reset();
    // bgr is CV_8UC3; timestamp is a finite, nonnegative source time in seconds.
    // Inputs are not modified or retained. The library creates no threads or global OpenCV settings.
    TrackingResult process(const ::cv::Mat& bgr,double timestamp,const FrameMasks& masks={},
                           const std::function<void()>& checkpoint=[]{});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace shapetrail
