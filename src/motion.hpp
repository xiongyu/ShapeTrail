#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace shapetrail::detail {
// Keep actual positive-weight samples before resampling.
// Gaussian smoothing expresses uncertainty; its unsupported tails are not measurements.
class MotionSampleSupport {
public:
    static constexpr double sigma=3.;
    void include(::cv::Point2f position,double weight,bool inside){
        if(inside && weight>0)positions_.push_back(position);
    }
    double nearest(::cv::Point2f point)const{
        double squared=std::numeric_limits<double>::infinity();
        for(const auto p:positions_){const auto delta=p-point;squared=std::min(squared,double(delta.dot(delta)));}
        return std::sqrt(squared);
    }
private:
    std::vector<::cv::Point2f> positions_;
};
} // namespace shapetrail::detail
