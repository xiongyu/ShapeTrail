#pragma once
#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>
#include <deque>
#include <functional>
#include <optional>
#include <vector>

namespace shapetrail::detail {
float median(const ::cv::Mat& values, const ::cv::Mat& mask = {});
::cv::Mat dilate(const ::cv::Mat& mask, int side);
// Potential occupancy changes background knowledge only; an edge peak does not enlarge an existing unknown region.
void excludeHistoryCandidate(::cv::Mat& originalMask,::cv::Point2f point,double radius,
    const ::cv::Mat& entityFootprint={});
struct CircleObservation { ::cv::Point2f point; double support; };
// Learn background only from confirmed white circles or squares, never from predicted positions.
class CircleBackground {
public:
    explicit CircleBackground(bool square=false):square_(square){}
    static bool isDisk(const ::cv::Mat&);
    static bool isSquare(const ::cv::Mat&);
    // Input residuals and visibility use half resolution; positions return in processing-canvas coordinates.
    static std::optional<CircleObservation> component(const ::cv::Mat& strong,double radius,
        bool square=false,const ::cv::Mat& visible={},bool refineSquare=false);
    void remember(const ::cv::Mat& gray,const ::cv::Mat& transient,const ::cv::Mat& white,double time);
    std::optional<CircleObservation> observe(const ::cv::Mat& gray,const ::cv::Mat& transient,double radius,bool refineSquare=false) const;
    bool recurring() const { return recurring_; }
    bool square() const { return square_; }
private:
    static std::vector<::cv::Mat> squareKernels(double radius);
    static std::optional<CircleObservation> componentImpl(const ::cv::Mat& strong,double radius,
        bool square,const ::cv::Mat& visible,const std::vector<::cv::Mat>* kernels);
    struct SquareModel {double radius;std::vector<::cv::Mat> kernels;};
    mutable std::deque<SquareModel> squareModels_;
    struct Reference {::cv::Mat image,valid,key; double at;};
    std::optional<CircleObservation> referenceObservation(const ::cv::Mat& image,const ::cv::Mat& currentValid,
        double radius,const Reference& reference,bool refineSquare)const;
    std::deque<Reference> references_;
    double last_ = -1e20;
    bool recurring_ = false;
    bool square_ = false;
};

// Registration evidence belongs to this residual, not to an unrelated frame.
struct PhaseResidual {
    ::cv::Mat signal,visible;double noise=0;
    ::cv::Mat refinedSignal,refinedVisible,warpKnown;
    bool local=false;
};
struct PhaseReach { ::cv::Point2f anchor;double radius,age; };
struct PhaseObservation {::cv::Point2f point;double support=0,angle=0;};
struct WhiteObservation {::cv::Point2f point;::cv::Mat footprint;double angle=0,score=0;};
struct WhiteAssessment {std::optional<WhiteObservation> observation;bool ambiguous=false;};
// Keep initial white-shape identity. Unknown pixels and fitted footprints cannot provide observed support.
class WhiteShape {
public:
    explicit WhiteShape(const ::cv::Mat& model);
    const ::cv::Mat& model()const{return model_;}
    bool agrees(const ::cv::Mat& shape,::cv::Point2f point)const;
    ::cv::Mat footprint(::cv::Point2f point,double angle,::cv::Size size)const;
    WhiteAssessment observe(const ::cv::Mat& white,const ::cv::Mat& ignored,::cv::Point2f prediction,
        double radius,double angle,const std::function<void()>& checkpoint)const;
private:
    std::optional<WhiteObservation> refine(const ::cv::Mat& white,const ::cv::Mat& ignored,::cv::Point2f point,
        int angle,::cv::Point2f prediction,double radius,const std::function<void()>& checkpoint)const;
    ::cv::Mat model_;
    std::vector<::cv::Mat> kernels_;
    int side_=0;
    double minimumSupport_=0;
};
// Reconstruct recurring backgrounds from past frames; target and caller-masked pixels are unknown.
class ShapePhaseBackground {
public:
    void clearHistory();
    void setModel(const ::cv::Mat& white,::cv::Point2f center);
    void setTemplate(const ::cv::Mat& model);
    void learnWhite(const ::cv::Mat& model,const ::cv::Mat& shape,const ::cv::Mat& ignored);
    // Return the fitted half-resolution footprint at full resolution, including the existing blur support.
    ::cv::Mat entityFootprint(::cv::Point2f point,double angle,::cv::Size size)const;
    void remember(const ::cv::Mat& gray,const ::cv::Mat& blocked,double time);
    std::optional<PhaseResidual> observe(const ::cv::Mat& gray,const ::cv::Mat& ignored,double time,
        const std::function<void()>& checkpoint,std::optional<PhaseReach> reach={});
    std::optional<PhaseObservation> fit(const PhaseResidual&,const ::cv::Mat& ignored,double radius,
        ::cv::Point2f prediction,::cv::Point2f anchor,double age,const std::function<void()>& checkpoint)const;
    // 分开记录无参考、已匹配但证据不足、出现强竞争、唯一候选。
    struct Match { bool matched=false,ambiguous=false; std::optional<PhaseObservation> observation; };
    void rememberMeasured(const ::cv::Mat& gray,const ::cv::Mat& blocked,double time);
    Match matchMeasured(const ::cv::Mat& gray,const ::cv::Mat& ignored,double time,double radius,
        ::cv::Point2f prediction,::cv::Point2f anchor,double age,const std::function<void()>& checkpoint)const;
private:
    std::optional<PhaseObservation> fitSignal(const ::cv::Mat& signal,const ::cv::Mat& visible,
        const ::cv::Mat& ignored,double radius,::cv::Point2f prediction,::cv::Point2f anchor,double age,
        bool& ambiguous,const std::function<void()>& checkpoint,bool local=false)const;
    struct Sample {
        double at;
        ::cv::Mat gray,valid,thumbnail,known;
        double difference(const ::cv::Mat& current,const ::cv::Mat& usable)const;
    };
    std::deque<Sample> samples_;
    struct Reference {int id;double at;::cv::Mat image,blocked,key;};
    struct Pair {int a,b;bool local;::cv::Mat forward,backward;};
    struct Run {int y,begin,end;};
    struct Kernel {::cv::Mat inside;double ni;std::vector<Run> runs;};
    std::deque<Reference> references_;
    std::deque<Pair> pairs_;
    std::vector<Kernel> kernels_;
    ::cv::Mat model_;
    bool completeGeometryAcquired_=false;
    int sequence_=0;
    ::cv::Ptr<::cv::DISOpticalFlow> flow_=::cv::DISOpticalFlow::create(::cv::DISOpticalFlow::PRESET_MEDIUM);
    ::cv::Ptr<::cv::DISOpticalFlow> coarseFlow_;
};
} // namespace shapetrail::detail
