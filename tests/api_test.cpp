#include <shapetrail/tracker.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main(){
    int failures=0;
    const auto check=[&](bool ok,const char* why){if(!ok){++failures;std::cerr<<why<<'\n';}};
    const auto invalid=[&](const auto& operation){try{operation();return false;}catch(const std::invalid_argument&){return true;}};
    cv::Mat large(200,340,CV_8UC3);cv::RNG rng(42);rng.fill(large,cv::RNG::UNIFORM,30,150);
    cv::Mat frame=large(cv::Rect(5,5,320,180)); // Non-contiguous image storage must be supported.
    const cv::Rect roi(40,10,240,160);const cv::Point center(160,90);
    cv::circle(frame,center,18,{255,255,255},cv::FILLED);const auto original=frame.clone();
    shapetrail::Tracker tracker(roi);
    check(tracker.processingSize()==cv::Size(240,160),"processing dimensions");
    const auto first=tracker.process(frame,0);
    check(first.observed() && cv::norm(*first.point-cv::Point2f(center))<2,"original-image coordinates");
    check(first.box && roi.contains(first.box->tl()) && roi.contains(first.box->br()-cv::Point(1,1)),"bounds remain in ROI");
    check(cv::norm(frame,original,cv::NORM_INF)==0,"input image must not change");
    const cv::Mat flash(frame.size(),frame.type(),cv::Scalar::all(255));
    const auto pause=tracker.process(flash,.03);
    check(pause.recovering && !pause.point && !pause.box,"a single flash breaks continuity");
    check(!tracker.process(frame,.06).observed(),"first return must not publish a point");
    check(!tracker.process(frame,.06).observed(),"duplicate source time cannot confirm recovery");
    check(tracker.process(frame,.10).observed(),"independent measurements recover the original entity");
    const cv::Mat allUnknown(tracker.processingSize(),CV_8U,cv::Scalar(1));
    const auto masked=tracker.process(frame,.14,{allUnknown,allUnknown,allUnknown});
    check(masked.recovering && !masked.observed() && !masked.point && !masked.box,"fully unknown regions break continuity");
    check(!tracker.process(frame,.18).observed() && tracker.process(frame,.22).observed(),"full masks require independent recovery");
    shapetrail::Tracker separate(roi);shapetrail::FrameMasks masks;
    masks.initialization=cv::Mat(tracker.processingSize(),CV_8U,cv::Scalar(1));
    check(!separate.process(frame,0,masks).observed(),"caller mask excludes initialization");
    check(cv::countNonZero(masks.initialization!=1)==0,"input mask must not change");
    separate.reset();const auto again=separate.process(frame,0);
    check(again.observed() && first.point==again.point,"reset and independent instances");
    masks.observation=cv::Mat(4,4,CV_8U);
    check(invalid([&]{tracker.process(frame,.1,masks);}),"wrong mask dimensions must reject");
    masks.observation=cv::Mat(tracker.processingSize(),CV_32F);
    check(invalid([&]{tracker.process(frame,.1,masks);}),"wrong mask type must reject");
    check(invalid([&]{tracker.process(cv::Mat(180,320,CV_8U),.1);}),"wrong image type must reject");
    check(invalid([&]{tracker.process(frame,std::numeric_limits<double>::quiet_NaN());}),"nonfinite time must reject");
    check(invalid([&]{tracker.process(frame,-1);}),"negative time must reject");
    check(invalid([&]{shapetrail::Tracker tiny({0,0,10,10});}),"invalid ROI must reject");
    bool cancelled=false;try{tracker.process(frame,.1,{},[]{throw std::runtime_error("cancel");});}catch(const std::runtime_error&){cancelled=true;}
    check(cancelled,"cancellation propagates");tracker.reset();
    auto moved=std::move(tracker);check(moved.process(frame,0).observed(),"movable instance remains usable");
    shapetrail::Tracker scaled({0,0,752,500});check(scaled.processingSize()==cv::Size(480,319),"normalized canvas dimensions");
    std::cout<<"failures="<<failures<<'\n';return failures?1:0;
}
