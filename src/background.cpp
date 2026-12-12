#include "background.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <limits>
#include <set>
#include <numeric>
#include <utility>

namespace shapetrail::detail {
float median(const ::cv::Mat& values,const ::cv::Mat& mask){
    CV_Assert(values.type()==CV_32F || values.type()==CV_8U);
    CV_Assert(mask.empty() || (mask.type()==CV_8U && mask.size()==values.size()));
    std::vector<float> samples; samples.reserve(values.total());
    for(int y=0;y<values.rows;++y)for(int x=0;x<values.cols;++x)if(mask.empty() || mask.at<uchar>(y,x))
        samples.push_back(values.type()==CV_8U?float(values.at<uchar>(y,x)):values.at<float>(y,x));
    if(samples.empty())return 255;
    const auto middle=samples.begin()+samples.size()/2;std::nth_element(samples.begin(),middle,samples.end());
    return samples.size()%2 ? *middle : (*middle+*std::max_element(samples.begin(),middle))*.5f;
}
::cv::Mat dilate(const ::cv::Mat& mask,int side){::cv::Mat result;::cv::dilate(mask,result,::cv::Mat::ones(side,side,CV_8U));return result;}
void excludeHistoryCandidate(::cv::Mat& originalMask,::cv::Point2f point,double radius,const ::cv::Mat& entityFootprint){
    if(!entityFootprint.empty()){originalMask|=entityFootprint;return;}
    const ::cv::Point center(int(std::nearbyint(point.x)),int(std::nearbyint(point.y)));
    if(!::cv::Rect(0,0,originalMask.cols,originalMask.rows).contains(center) || originalMask.at<uchar>(center))return;
    // An edge peak within an unknown entity does not establish a second entity.
    ::cv::circle(originalMask,center,int(radius*1.65),255,::cv::FILLED);
}
namespace {
::cv::Mat stride(const ::cv::Mat& image,int step){
    ::cv::Mat out((image.rows+step-1)/step,(image.cols+step-1)/step,image.type());
    for(int y=0;y<out.rows;++y)for(int x=0;x<out.cols;++x){if(image.type()==CV_8U)out.at<uchar>(y,x)=image.at<uchar>(y*step,x*step);else out.at<float>(y,x)=image.at<float>(y*step,x*step);}return out;
}
::cv::Mat signature(const ::cv::Mat& image){
    ::cv::Mat thumb,key;::cv::resize(image,thumb,{32,24},0,0,::cv::INTER_AREA);
    ::cv::hconcat(thumb.colRange(0,9),thumb.colRange(23,32),key);key.convertTo(key,CV_32F);
    ::cv::Scalar mean,sd;::cv::meanStdDev(key,mean,sd);return (key-mean[0])/std::max(1.,sd[0]);
}
double distance(const ::cv::Mat& a,const ::cv::Mat& b){::cv::Mat difference;::cv::absdiff(a,b,difference);::cv::min(difference,1,difference);return ::cv::mean(difference)[0];}

// 容量用尽时移除最密集三帧中的中间帧，保留真实时间跨度和两端的原图。
template<class T> void limitHistory(std::deque<T>& items){
    while(items.size()>96){
        size_t remove=1;
        double span=std::numeric_limits<double>::infinity();
        for(size_t i=1;i+1<items.size();++i){
            const double gap=items[i+1].at-items[i-1].at;
            if(gap<span){span=gap;remove=i;}
        }
        items.erase(items.begin()+remove);
    }
}

bool completeOuterBoundary(const ::cv::Mat& shape,const ::cv::Mat& ignored){
    std::vector<std::vector<::cv::Point>> contours;
    ::cv::findContours(shape,contours,::cv::RETR_EXTERNAL,::cv::CHAIN_APPROX_NONE);
    if(contours.empty())return false;
    ::cv::Mat edge=::cv::Mat::zeros(shape.size(),CV_8U);::cv::drawContours(edge,contours,-1,255,1);
    if(::cv::countNonZero(edge.row(0)) || ::cv::countNonZero(edge.row(edge.rows-1))
            || ::cv::countNonZero(edge.col(0)) || ::cv::countNonZero(edge.col(edge.cols-1)))return false;
    // Segmentation already excludes unknown pixels; check contour adjacency instead of direct overlap.
    return ::cv::countNonZero(edge&dilate(ignored,3))==0;
}

bool entitiesOverlap(const ::cv::Mat& first,::cv::Point firstCenter,const ::cv::Mat& second,::cv::Point secondCenter){
    const ::cv::Rect a(firstCenter-::cv::Point(first.cols/2,first.rows/2),first.size());
    const ::cv::Rect b(secondCenter-::cv::Point(second.cols/2,second.rows/2),second.size());
    const auto overlap=a&b;if(overlap.empty())return false;
    const auto aa=first(::cv::Rect(overlap.tl()-a.tl(),overlap.size()));
    const auto bb=second(::cv::Rect(overlap.tl()-b.tl(),overlap.size()));
    return ::cv::countNonZero((aa>0)&(bb>0))>0;
}

::cv::Mat registrationImage(const ::cv::Mat& image,const ::cv::Mat& known){
    ::cv::Mat value;image.convertTo(value,CV_8U);value.setTo(0,known==0);
    const int count=::cv::countNonZero(known);
    if(count && size_t(count)<known.total()){
        ::cv::Mat completed;::cv::inpaint(value,known==0,completed,3,::cv::INPAINT_TELEA);value=std::move(completed);
    }
    return value;
}

void refineRefraction(const ::cv::Mat& gray,const ::cv::Mat& expected,PhaseResidual& result,
        const std::function<void()>& check,bool local=false){
    // Inpainting is used only for registration. Support uses measured grayscale and known neighborhoods.
    ::cv::erode(result.visible,result.refinedVisible,::cv::Mat::ones(3,3,CV_8U),{-1,-1},1,::cv::BORDER_CONSTANT,0);
    result.refinedSignal=::cv::Mat::zeros(gray.size(),CV_32F);
    result.warpKnown=::cv::Mat::zeros(gray.size(),CV_8U);
    if(!::cv::countNonZero(result.refinedVisible))return;
    check();const auto source=registrationImage(gray,result.visible);check();const auto target=registrationImage(expected,result.visible);check();
    ::cv::Mat forward,backward;
    const int preset=local?::cv::DISOpticalFlow::PRESET_FAST : ::cv::DISOpticalFlow::PRESET_MEDIUM;
    ::cv::DISOpticalFlow::create(preset)->calc(source,target,forward);check();
    ::cv::DISOpticalFlow::create(preset)->calc(target,source,backward);check();
    ::cv::Mat qx(gray.size(),CV_32F),qy(gray.size(),CV_32F),rx(gray.size(),CV_32F),ry(gray.size(),CV_32F);
    for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x){const auto f=forward.at<::cv::Point2f>(y,x);qx.at<float>(y,x)=x+f.x;qy.at<float>(y,x)=y+f.y;}
    ::cv::Mat back;::cv::remap(backward,back,qx,qy,::cv::INTER_LINEAR,::cv::BORDER_CONSTANT);
    for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x){const auto b=back.at<::cv::Point2f>(y,x);rx.at<float>(y,x)=qx.at<float>(y,x)+b.x;ry.at<float>(y,x)=qy.at<float>(y,x)+b.y;}
    result.warpKnown=result.refinedVisible.clone();::cv::Mat known;result.refinedVisible.convertTo(known,CV_32F,1./255);
    for(const auto& coordinates:{std::pair{qx,qy},std::pair{rx,ry}}){
        ::cv::Mat sampled;::cv::remap(known,sampled,coordinates.first,coordinates.second,::cv::INTER_LINEAR,::cv::BORDER_CONSTANT);
        for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x){const float px=coordinates.first.at<float>(y,x),py=coordinates.second.at<float>(y,x);
            if(sampled.at<float>(y,x)<1 || !(px>=0 && py>=0 && px<gray.cols-1 && py<gray.rows-1))result.warpKnown.at<uchar>(y,x)=0;}
    }
    ::cv::Mat current,background,warped,cycle;::cv::GaussianBlur(gray,current,{3,3},.6);current.convertTo(current,CV_32F);
    ::cv::GaussianBlur(expected,background,{3,3},.6);::cv::remap(background,warped,qx,qy,::cv::INTER_LINEAR,::cv::BORDER_CONSTANT);
    ::cv::remap(current,cycle,rx,ry,::cv::INTER_LINEAR,::cv::BORDER_CONSTANT);
    const float limit=float(2.2*result.noise+2);
    for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x){
        const float value=current.at<float>(y,x);
        if(std::abs(value-cycle.at<float>(y,x))>limit || !(std::abs(rx.at<float>(y,x)-x)<1 && std::abs(ry.at<float>(y,x)-y)<1))result.warpKnown.at<uchar>(y,x)=0;
        if(!result.refinedVisible.at<uchar>(y,x))continue;
        const float original=result.signal.at<float>(y,x);
        // Allow brightening during opacity blending; unexplained darkening is not shape evidence.
        result.refinedSignal.at<float>(y,x)=result.warpKnown.at<uchar>(y,x)
            ?std::max(0.f,original-std::max(0.f,warped.at<float>(y,x)-value-limit)):original;
    }
    check();
}

// 旋转模板在半尺寸画布上，原图须覆盖两侧半径、峰值邻格和双向光流的边界。
void refineReachable(const ::cv::Mat& gray,const ::cv::Mat& expected,PhaseResidual& result,
                     const PhaseReach& reach,int templateSide,const std::function<void()>& check){
    const double distance=reach.radius*.6+gray.cols*.3*std::max(0.,reach.age);
    const ::cv::Rect bounds({},gray.size());
    if(!std::isfinite(distance) || distance>=std::max(gray.cols,gray.rows)){
        refineRefraction(gray,expected,result,check);return;
    }
    const int extent=int(std::ceil(distance))+templateSide+28;
    const ::cv::Point anchor(int(std::nearbyint(reach.anchor.x)),int(std::nearbyint(reach.anchor.y)));
    const auto roi=::cv::Rect(anchor-::cv::Point(extent,extent),::cv::Size(2*extent+1,2*extent+1))&bounds;
    if(roi.empty() || roi.area()>.8*gray.total()){
        refineRefraction(gray,expected,result,check);return;
    }
    PhaseResidual part{result.signal(roi),result.visible(roi),result.noise};
    refineRefraction(gray(roi),expected(roi),part,check,true);
    // 恢复到原画布后再缩放。奇数宽高、边缘裁切不改变候选的坐标或有效面积。
    const auto restore=[&](const ::cv::Mat& source,::cv::Mat& dest){
        dest=::cv::Mat::zeros(gray.size(),source.type());source.copyTo(dest(roi));
    };
    restore(part.refinedVisible,result.refinedVisible);
    restore(part.refinedSignal,result.refinedSignal);
    restore(part.warpKnown,result.warpKnown);
}
}
bool CircleBackground::isDisk(const ::cv::Mat& shape){
    std::vector<::cv::Point> points;::cv::findNonZero(shape,points);if(points.size()<45)return false;
    ::cv::Point2d mean{};for(auto p:points)mean+=::cv::Point2d(p);mean*=1./points.size();
    size_t inside=0;for(auto p:points){auto d=::cv::Point2d(p)-mean;if(d.dot(d)<=points.size()/std::numbers::pi)++inside;}
    return inside>=.97*points.size();
}
bool CircleBackground::isSquare(const ::cv::Mat& shape){
    std::vector<::cv::Point> points;::cv::findNonZero(shape,points);if(points.size()<45)return false;
    double bestArea=std::numeric_limits<double>::infinity(),bestWidth=0,bestHeight=0;
    double minSpan=std::numeric_limits<double>::infinity(),maxSpan=0;
    // Sample orientation at two-degree intervals; the exterior extent tolerates internal occlusion.
    for(int i=0;i<45;++i){
        const double angle=i*(std::numbers::pi/90),c=std::cos(angle),s=std::sin(angle);
        double minU=std::numeric_limits<double>::infinity(),minV=minU,maxU=-minU,maxV=-minU;
        for(const auto p:points){const double u=p.x*c+p.y*s,v=-p.x*s+p.y*c;
            minU=std::min(minU,u);maxU=std::max(maxU,u);minV=std::min(minV,v);maxV=std::max(maxV,v);}
        const double w=maxU-minU+1,h=maxV-minV+1;
        if(w*h<bestArea){bestArea=w*h;bestWidth=w;bestHeight=h;}
        minSpan=std::min({minSpan,w,h});maxSpan=std::max({maxSpan,w,h});
    }
    return points.size()/bestArea>.65 && std::min(bestWidth,bestHeight)/std::max(bestWidth,bestHeight)>.85
        && maxSpan/minSpan>1.3;
}
void CircleBackground::remember(const ::cv::Mat& gray,const ::cv::Mat& transient,const ::cv::Mat& white,double time){
    if(time-last_<1./40)return;::cv::Mat image;::cv::pyrDown(gray,image);
    ::cv::Scalar mean,sd;::cv::meanStdDev(image,mean,sd);if(sd[0]<12)return;
    const auto valid=stride(dilate(dilate(white,9)|transient,5),2)==0;const auto key=signature(image);
    if(!recurring_){bool changed=false;for(auto i=references_.rbegin();i!=references_.rend();++i){const auto d=distance(i->key,key);if(changed && time-i->at>=.5 && d<.12){recurring_=true;break;}changed|=d>.45;}}
    references_.push_back({image,valid,key,time});if(references_.size()>96)references_.pop_front();last_=time;
}
std::optional<CircleObservation> CircleBackground::observe(const ::cv::Mat& gray,const ::cv::Mat& transient,double radius,bool refineSquare)const{
    if(references_.size()<3)return {};::cv::Mat image;::cv::pyrDown(gray,image);const auto key=signature(image);
    size_t index=0;double best=1e20;std::vector<double> distances;
    for(size_t i=0;i<references_.size();++i){const auto d=distance(references_[i].key,key);distances.push_back(d);if(d<best){best=d;index=i;}}
    if(best>.45)return {};
    std::vector<size_t> alternatives{index};
    for(size_t i=0;i<distances.size() && alternatives.size()<4;++i)if(i!=index && std::abs(distances[i]-best)<=1e-6)alternatives.push_back(i);
    const ::cv::Mat currentValid=stride(dilate(transient,5),2)==0;std::optional<CircleObservation> accepted;
    for(const auto i:alternatives){
        const auto candidate=referenceObservation(image,currentValid,radius,references_[i],refineSquare);
        if(!candidate)continue;
        if(!accepted)accepted=candidate;
        else if(::cv::norm(candidate->point-accepted->point)>radius && candidate->support>.70*accepted->support)return {};
    }
    // Equivalent references cover their own unknown regions without pooling support; distinct peaks remain ambiguous.
    return accepted;
}
std::optional<CircleObservation> CircleBackground::referenceObservation(const ::cv::Mat& image,const ::cv::Mat& currentValid,
        double radius,const Reference& reference,bool refineSquare)const{
    const auto* ref=&reference;
    const ::cv::Mat valid=ref->valid & currentValid, sample=stride(valid,4);
    if(::cv::countNonZero(sample)<100)return {};
    const auto old=stride(ref->image,4), current=stride(image,4);::cv::Scalar om,os,nm,ns;
    ::cv::meanStdDev(old,om,os,sample);::cv::meanStdDev(current,nm,ns,sample);if(std::min(os[0],ns[0])<10)return {};
    ::cv::Mat expected,floating,difference;ref->image.convertTo(expected,CV_32F);image.convertTo(floating,CV_32F);
    expected=(expected-om[0])*(ns[0]/os[0])+nm[0];::cv::absdiff(floating,expected,difference);
    const auto noise=median(stride(difference,4),sample);if(noise>12)return {};
    const ::cv::Mat strong=(difference>std::max(9.,4*noise+3.)) & valid;
    const std::vector<::cv::Mat>* kernels=nullptr;
    if(square_ && refineSquare){
        auto found=std::find_if(squareModels_.begin(),squareModels_.end(),[&](const auto& model){return model.radius==radius/2;});
        if(found==squareModels_.end()){
            squareModels_.push_back({radius/2,squareKernels(radius/2)});
            if(squareModels_.size()>8)squareModels_.pop_front();
            found=std::prev(squareModels_.end());
        }
        kernels=&found->kernels;
    }
    return componentImpl(strong,radius/2,square_,valid,kernels);
}
std::vector<::cv::Mat> CircleBackground::squareKernels(double radius){
    const int pad=int(std::ceil(radius*2));const float side=float(std::sqrt(std::numbers::pi)*radius);
    std::vector<::cv::Mat> kernels;
    for(int angle=0;angle<90;angle+=6){
        ::cv::Mat kernel=::cv::Mat::zeros(2*pad+1,2*pad+1,CV_32F);
        ::cv::Point2f corners[4];::cv::RotatedRect({float(pad),float(pad)},{side,side},float(angle)).points(corners);
        std::vector<::cv::Point> points;for(const auto p:corners)points.emplace_back(int(std::nearbyint(p.x)),int(std::nearbyint(p.y)));
        ::cv::fillConvexPoly(kernel,points,1.);kernels.push_back(std::move(kernel));
    }
    return kernels;
}
std::optional<CircleObservation> CircleBackground::component(const ::cv::Mat& strong,double radius,bool square,const ::cv::Mat& visible,bool refineSquare){
    const auto kernels=square && refineSquare?squareKernels(radius):std::vector<::cv::Mat>{};
    return componentImpl(strong,radius,square,visible,kernels.empty()?nullptr:&kernels);
}
std::optional<CircleObservation> CircleBackground::componentImpl(const ::cv::Mat& strong,double radius,bool square,const ::cv::Mat& visible,const std::vector<::cv::Mat>* kernels){
    const int half=std::max(1,int(std::nearbyint(radius*.16)));::cv::Mat grouped;
    ::cv::morphologyEx(strong,grouped,::cv::MORPH_CLOSE,::cv::getStructuringElement(::cv::MORPH_ELLIPSE,{2*half+1,2*half+1}));
    ::cv::Mat labels,stats,centers;const int count=::cv::connectedComponentsWithStats(grouped,labels,stats,centers);
    std::vector<int> votes(count,0);for(int y=0;y<strong.rows;++y)for(int x=0;x<strong.cols;++x)if(strong.at<uchar>(y,x))++votes[labels.at<int>(y,x)];
    struct Candidate {CircleObservation value;int label;::cv::Rect bounds;};
    const double area=std::numbers::pi*radius*radius;std::vector<Candidate> candidates;
    for(int i=1;i<count;++i){
        const int x=stats.at<int>(i,0),y=stats.at<int>(i,1),w=stats.at<int>(i,2),h=stats.at<int>(i,3),mass=stats.at<int>(i,4);
        if(!(mass>.38*area && mass<2.4*area && w>1.2*radius && w<3.2*radius && h>1.2*radius && h<3.2*radius))continue;
        const double support=votes[i]/area;if(support<.22)continue;
        const int available=visible.empty()?w*h : ::cv::countNonZero(visible(::cv::Rect(x,y,w,h)));
        if(square && mass<.40*available)continue;
        const double cx=(w-1)/2.,cy=(h-1)/2.;int inside=0;
        if(!square){
            for(int py=0;py<h;++py)for(int px=0;px<w;++px)if(labels.at<int>(y+py,x+px)==i && (px-cx)*(px-cx)+(py-cy)*(py-cy)<=std::pow(1.6*radius,2))++inside;
            if(inside<.95*mass)continue;
        }
        candidates.push_back({{{float(2*(x+cx)),float(2*(y+cy))},support},i,{x,y,w,h}});
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.value.support>b.value.support;});
    if(candidates.empty() || (candidates.size()>1 && candidates[1].value.support>.7*candidates[0].value.support))return {};
    auto winner=candidates.front();
    if(square && !visible.empty() && kernels){
        const auto bounds=winner.bounds;const int pad=int(std::ceil(radius*2));
        const int x0=std::max(0,bounds.x-pad),y0=std::max(0,bounds.y-pad);
        const ::cv::Rect crop(x0,y0,std::min(strong.cols,bounds.x+bounds.width+pad)-x0,
            std::min(strong.rows,bounds.y+bounds.height+pad)-y0);
        if(::cv::countNonZero(visible(crop))!=crop.area()){
            ::cv::Mat known,data;const ::cv::Mat valid=visible(crop)>0,positive=(labels(crop)==winner.label)&(strong(crop)>0);
            valid.convertTo(known,CV_32F,1./255);positive.convertTo(data,CV_32F,1./255);
            const double total=::cv::sum(data)[0];double best=-1;
            for(const auto& kernel:*kernels){
                ::cv::Mat inside,available;::cv::filter2D(data,inside,-1,kernel,{-1,-1},0,::cv::BORDER_CONSTANT);
                ::cv::filter2D(known,available,-1,kernel,{-1,-1},0,::cv::BORDER_CONSTANT);
                for(int y=0;y<bounds.height;++y)for(int x=0;x<bounds.width;++x){
                    const int px=bounds.x-x0+x,py=bounds.y-y0+y;
                    const double support=std::nearbyint(inside.at<float>(py,px)),visibleArea=std::nearbyint(available.at<float>(py,px));
                    const double score=support/std::max(total+visibleArea-support,1.);
                    if(score>best){best=score;winner.value.point={float(2*(bounds.x+x)),float(2*(bounds.y+y))};}
                }
            }
            // Refine only an already unique component, without adding support or changing acceptance limits.
        }
    }
    return winner.value;
}

void ShapePhaseBackground::clearHistory(){references_.clear();pairs_.clear();samples_.clear();}

double ShapePhaseBackground::Sample::difference(const ::cv::Mat& current,const ::cv::Mat& usable)const{
    int common=0,changed=0;
    for(int y=0;y<current.rows;++y){
        const auto *a=thumbnail.ptr<uchar>(y),*b=current.ptr<uchar>(y),*ma=known.ptr<uchar>(y),*mb=usable.ptr<uchar>(y);
        for(int x=0;x<current.cols;++x)if(ma[x] && mb[x]){
            ++common;changed+=std::abs(a[x]-b[x])>5;
        }
    }
    return common<.4*current.total()?1.:double(changed)/common;
}

// 实测背景与插值参考分开保存。遮罩里的像素不参与后续前景计分。
void ShapePhaseBackground::rememberMeasured(const ::cv::Mat& gray,const ::cv::Mat& blocked,double time){
    while(!samples_.empty() && time-samples_.front().at>12)samples_.pop_front();
    const ::cv::Mat valid=blocked==0;
    if(::cv::countNonZero(valid)<.5*gray.total())return;
    const auto thumbnail=stride(gray,12),known=stride(valid,12);
    // 同相原图保留互补的已知区域，新近重复帧不能顶掉唯一合格的旧参考。
    auto replace=samples_.end();
    int copies=0,leastCoverage=std::numeric_limits<int>::max();
    const int coverage=::cv::countNonZero(known);
    for(auto it=samples_.begin();it!=samples_.end();++it){
        if(it->difference(thumbnail,known)>.035)continue;
        const int previous=::cv::countNonZero(it->known);
        if(time-it->at<=.9){
            if(previous>=coverage)return;
            replace=it;copies=2;break;
        }
        ++copies;
        if(previous<leastCoverage){leastCoverage=previous;replace=it;}
    }
    if(copies>=2){
        if(leastCoverage!=std::numeric_limits<int>::max() && coverage<leastCoverage && time-replace->at<6)return;
        samples_.erase(replace);
    }
    samples_.push_back({time,gray.clone(),valid,thumbnail,known});
    limitHistory(samples_);
}

ShapePhaseBackground::Match ShapePhaseBackground::matchMeasured(const ::cv::Mat& gray,const ::cv::Mat& ignored,
        double time,double radius,::cv::Point2f prediction,::cv::Point2f anchor,double age,
        const std::function<void()>& check)const{
    if(kernels_.empty() || samples_.empty())return {};
    const auto thumbnail=stride(gray,12);
    const ::cv::Mat known=stride(ignored,12)==0;
    struct Ranked {const Sample* sample;double error;};
    std::vector<Ranked> ranked;
    for(const auto& ref:samples_){
        if(time-ref.at<=.9 || time-ref.at>12)continue;
        const double error=ref.difference(thumbnail,known);
        if(error<.16)ranked.push_back({&ref,error});
    }
    std::stable_sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a.error<b.error;});
    Match result;
    std::vector<PhaseObservation> proposals;
    for(size_t i=0;i<std::min<size_t>(4,ranked.size());++i){
        check();
        const auto& ref=*ranked[i].sample;
        const ::cv::Mat valid=(ignored==0)&ref.valid;
        const int count=::cv::countNonZero(valid);
        if(count<.4*gray.total())continue;
        ::cv::Mat difference;::cv::absdiff(ref.gray,gray,difference);
        if(::cv::countNonZero((difference>5)&valid)>.13*count)continue;
        result.matched=true;
        // 直接比较同相原图，每张独立核验，不拼接不同参考的残片。
        const auto noise=median(stride(difference,8),stride(valid,8));
        ::cv::Mat signal;difference.convertTo(signal,CV_32F);
        ::cv::max(signal-2.2*noise-2,0,signal);signal.setTo(0,valid==0);
        bool ambiguous=false;
        auto candidate=fitSignal(signal,valid,ignored,radius,prediction,anchor,age,ambiguous,check,true);
        if(ambiguous){result.ambiguous=true;return result;}
        if(candidate)proposals.push_back(*candidate);
    }
    if(proposals.empty())return result;
    const auto best=std::max_element(proposals.begin(),proposals.end(),[](auto& a,auto& b){return a.support<b.support;});
    for(const auto& p:proposals)
        if(p.support>.70*best->support && ::cv::norm(p.point-best->point)>radius){result.ambiguous=true;return result;}
    result.observation=*best;
    return result;
}

void ShapePhaseBackground::remember(const ::cv::Mat& gray,const ::cv::Mat& blocked,double time){
    references_.push_back({++sequence_,time,gray.clone(),blocked.clone(),signature(gray)});
    while(!references_.empty() && time-references_.front().at>12)references_.pop_front();
    limitHistory(references_);
    std::set<int> live;for(const auto& reference:references_)live.insert(reference.id);
    std::erase_if(pairs_,[&](const auto& pair){return !live.contains(pair.a) || !live.contains(pair.b);});
}

void ShapePhaseBackground::setModel(const ::cv::Mat& white,::cv::Point2f center){
    const auto box=::cv::boundingRect(white);int side=int(std::ceil(std::hypot(box.width,box.height)))+10;if(side%2==0)++side;
    ::cv::Mat crop,model;::cv::getRectSubPix(white,{side,side},center,crop);const ::cv::Mat binary=crop>127;binary.convertTo(model,CV_32F,1./255);
    setTemplate(model);
}

void ShapePhaseBackground::setTemplate(const ::cv::Mat& source){
    if(source.size()==model_.size() && source.type()==model_.type() && ::cv::norm(source,model_,::cv::NORM_INF)==0)return;
    model_=source.clone();
    ::cv::Mat model;const int small=(source.rows/2)|1;::cv::resize(source,model,{small,small},0,0,::cv::INTER_AREA);model=(model>.5);model/=255;
    kernels_.clear();
    for(int angle=0;angle<360;angle+=15){
        ::cv::Mat rotated,inside;
        ::cv::warpAffine(model,rotated,::cv::getRotationMatrix2D({float(small/2),float(small/2)},angle,1),model.size(),::cv::INTER_NEAREST);
        rotated.convertTo(inside,CV_32F);
        auto& kernel=kernels_.emplace_back(Kernel{inside,::cv::sum(inside)[0],{}});
        // 每行可能有多段，不能把星形的凹口填成实体。
        for(int y=0;y<inside.rows;++y){
            const auto* row=inside.ptr<float>(y);
            for(int x=0;x<inside.cols;){
                if(!row[x]){++x;continue;}
                const int start=x;
                while(x<inside.cols && row[x])++x;
                kernel.runs.push_back({y,start,x});
            }
        }
    }
}

::cv::Mat ShapePhaseBackground::entityFootprint(::cv::Point2f point,double angle,::cv::Size size)const{
    if(kernels_.empty())return {};
    const auto& inside=kernels_[size_t(std::lround(angle/15))%kernels_.size()].inside;
    ::cv::Mat sampled=::cv::Mat::zeros((size.height+1)/2,(size.width+1)/2,CV_8U);
    const ::cv::Point center(int(std::nearbyint(point.x/2)),int(std::nearbyint(point.y/2)));
    const ::cv::Rect destination(center-::cv::Point(inside.cols/2,inside.rows/2),inside.size());
    const auto clipped=destination&::cv::Rect(0,0,sampled.cols,sampled.rows);
    if(!clipped.empty()){const ::cv::Mat pixels=inside>0;pixels(::cv::Rect(clipped.tl()-destination.tl(),clipped.size())).copyTo(sampled(clipped));}
    ::cv::Mat footprint;::cv::resize(sampled,footprint,size,0,0,::cv::INTER_NEAREST);
    ::cv::dilate(footprint,footprint,::cv::Mat::ones(3,3,CV_8U));return footprint;
}

void ShapePhaseBackground::learnWhite(const ::cv::Mat& model,const ::cv::Mat& shape,const ::cv::Mat& ignored){
    const bool complete=completeOuterBoundary(shape,ignored);
    if(!completeGeometryAcquired_ || complete)setTemplate(model);
    if(complete)completeGeometryAcquired_=true;
}

WhiteShape::WhiteShape(const ::cv::Mat& model):model_(model.clone()),side_((model.rows/2)|1){
    ::cv::Mat mask;::cv::resize(model_,mask,{side_,side_},0,0,::cv::INTER_AREA);
    const ::cv::Mat binary=mask>.5;binary.convertTo(mask,CV_32F,1./255);
    for(int angle=0;angle<360;angle+=5){
        ::cv::Mat rotated;::cv::warpAffine(mask,rotated,::cv::getRotationMatrix2D({float(side_/2),float(side_/2)},angle,1),mask.size(),::cv::INTER_NEAREST);
        kernels_.push_back(std::move(rotated));
    }
    minimumSupport_=::cv::sum(kernels_.front())[0]*.20;
    for(const auto& kernel:kernels_)minimumSupport_=std::min(minimumSupport_,::cv::sum(kernel)[0]*.20);
}

::cv::Mat WhiteShape::footprint(::cv::Point2f point,double angle,::cv::Size size)const{
    const float mid=(model_.rows-1)/2.f;auto transform=::cv::getRotationMatrix2D({mid,mid},angle,1);
    transform.at<double>(0,2)+=point.x-mid;transform.at<double>(1,2)+=point.y-mid;
    ::cv::Mat warped;::cv::warpAffine(model_,warped,transform,size,::cv::INTER_NEAREST);return warped>.5;
}

bool WhiteShape::agrees(const ::cv::Mat& shape,::cv::Point2f point)const{
    ::cv::Mat patch,values;::cv::getRectSubPix(shape,model_.size(),point,patch);
    const ::cv::Mat binary=patch>127;binary.convertTo(values,CV_32F,1./255);
    ::cv::resize(values,values,{side_,side_},0,0,::cv::INTER_AREA);const double area=::cv::sum(values)[0];if(area<=0)return false;
    // Normalize area only for identity comparison; do not change localization or support scale.
    const double scale=std::sqrt(::cv::sum(kernels_.front())[0]/area);
    ::cv::warpAffine(values,values,::cv::getRotationMatrix2D({float(side_/2),float(side_/2)},0,scale),{side_,side_},::cv::INTER_LINEAR);
    ::cv::Mat padded;::cv::copyMakeBorder(values,padded,1,1,1,1,::cv::BORDER_CONSTANT);
    // Tolerate centroid quantization in the half-resolution identity test without publishing that offset.
    for(int y=0;y<3;++y)for(int x=0;x<3;++x){
        const auto aligned=padded(::cv::Rect(x,y,side_,side_));const double total=::cv::sum(aligned)[0];
        for(const auto& kernel:kernels_)if(2*::cv::sum(kernel.mul(aligned))[0]/std::max(::cv::sum(kernel)[0]+total,1.)>=.86)return true;
    }
    return false;
}

std::optional<WhiteObservation> WhiteShape::refine(const ::cv::Mat& white,const ::cv::Mat& ignored,::cv::Point2f point,
        int angle,::cv::Point2f prediction,double radius,const std::function<void()>& check)const{
    const int side=model_.rows,half=side/2;
    const int x0=std::max(0,int(std::floor(point.x))-3-half),y0=std::max(0,int(std::floor(point.y))-3-half);
    const int x1=std::min(white.cols,int(std::floor(point.x))+4+half),y1=std::min(white.rows,int(std::floor(point.y))+4+half);
    if(std::min(x1-x0,y1-y0)<side)return {};
    const ::cv::Rect crop(x0,y0,x1-x0,y1-y0);::cv::Mat available,values;
    const ::cv::Mat valid=ignored(crop)==0,binary=white(crop)>0;
    valid.convertTo(available,CV_32F,1./255);binary.convertTo(values,CV_32F,1./255);values=values.mul(available);
    ::cv::Mat sums;::cv::boxFilter(values,sums,-1,{side,side},{-1,-1},false,::cv::BORDER_CONSTANT);
    const auto total=sums(::cv::Rect(half,half,sums.cols-2*half,sums.rows-2*half));
    double maximum=0;std::optional<WhiteObservation> best;const double reach=std::max(radius*1.5,20.);
    for(int rotation=angle-4;rotation<=angle+4;++rotation){
        check();::cv::Mat kernel,positive,visible;
        ::cv::warpAffine(model_,kernel,::cv::getRotationMatrix2D({float(half),float(half)},rotation,1),model_.size(),::cv::INTER_NEAREST);
        ::cv::matchTemplate(values,kernel,positive,::cv::TM_CCORR);::cv::matchTemplate(available,kernel,visible,::cv::TM_CCORR);
        const double area=::cv::sum(kernel)[0];
        for(int y=0;y<total.rows;++y)for(int x=0;x<total.cols;++x){
            const ::cv::Point2f candidate(float(x+x0+half),float(y+y0+half));
            const double dx=double(candidate.x)-prediction.x,dy=double(candidate.y)-prediction.y,distance=dx*dx+dy*dy;
            if(distance>reach*reach)continue;
            const float p=positive.at<float>(y,x),n=visible.at<float>(y,x),sum=total.at<float>(y,x),score=2*p/std::max(n+sum,1.f);
            if(n<area*.25 || p<area*.20 || p<.82*n || p<.80*sum || score<.86)continue;
            const double prior=std::exp(-distance/(2*std::pow(std::max(radius,15.),2))),rank=score*(.9+.1*prior);
            if(rank>maximum){maximum=rank;best=WhiteObservation{candidate,{},double((rotation%360+360)%360),score};}
        }
    }
    return best;
}

WhiteAssessment WhiteShape::observe(const ::cv::Mat& white,const ::cv::Mat& ignored,::cv::Point2f prediction,
        double radius,double angle,const std::function<void()>& check)const{
    const double reach=std::max(radius*1.5,20.),margin=reach+side_+4;const int half=side_/2;
    const int x0=std::max(0,int(std::floor((prediction.x-margin)/2))*2),y0=std::max(0,int(std::floor((prediction.y-margin)/2))*2);
    const int x1=std::min(white.cols,int(std::ceil((prediction.x+margin)/2))*2),y1=std::min(white.rows,int(std::ceil((prediction.y+margin)/2))*2);
    const ::cv::Size size((x1-x0)/2,(y1-y0)/2);WhiteAssessment assessment;
    if(std::min(size.width,size.height)<side_)return assessment;
    const ::cv::Rect crop(x0,y0,x1-x0,y1-y0);::cv::Mat values,available;
    const ::cv::Mat binary=white(crop)>0,valid=ignored(crop)==0;
    binary.convertTo(values,CV_32F,1./255);valid.convertTo(available,CV_32F,1./255);
    ::cv::resize(values,values,size,0,0,::cv::INTER_AREA);::cv::resize(available,available,size,0,0,::cv::INTER_AREA);
    values=values.mul(available);
    const auto expected=footprint(prediction,angle,white.size());const int modelArea=::cv::countNonZero(expected);
    assessment.ambiguous=modelArea && ::cv::countNonZero(expected&(ignored==0))<modelArea*.25;
    if(::cv::sum(values)[0]<minimumSupport_)return assessment;
    ::cv::Mat sums;::cv::boxFilter(values,sums,-1,{side_,side_},{-1,-1},false,::cv::BORDER_CONSTANT);
    const auto total=sums(::cv::Rect(half,half,size.width-2*half,size.height-2*half));
    double best=0;::cv::Point2f selected;double selectedAngle=0;
    for(size_t index=0;index<kernels_.size();++index){
        check();const auto& kernel=kernels_[index];const double area=::cv::sum(kernel)[0];::cv::Mat visible,positive;
        ::cv::matchTemplate(available,kernel,visible,::cv::TM_CCORR);::cv::matchTemplate(values,kernel,positive,::cv::TM_CCORR);
        for(int y=0;y<total.rows;++y)for(int x=0;x<total.cols;++x){
            const ::cv::Point2f point(float(x0+2*(x+half)+.5),float(y0+2*(y+half)+.5));
            const double dx=double(point.x)-prediction.x,dy=double(point.y)-prediction.y,distance=dx*dx+dy*dy;if(distance>reach*reach)continue;
            const float n=visible.at<float>(y,x),p=positive.at<float>(y,x),sum=total.at<float>(y,x);
            if(n<area*.25 || p<area*.20)continue;
            const float recall=p/std::max(n,1.f),precision=p/std::max(sum,1.f),score=2*p/std::max(n+sum,1.f);
            // Occlusion or insufficient visible shape is ambiguous, not evidence of transparency.
            if(recall>=.60)assessment.ambiguous=true;
            if(recall<.82 || precision<.80 || score<.86)continue;
            const double prior=std::exp(-distance/(2*std::pow(std::max(radius,15.),2))),rank=score*(.9+.1*prior);
            if(rank>best){best=rank;selected=point;selectedAngle=double(index*5);}
        }
    }
    if(best<=0)return assessment;
    // Half-resolution proposes candidates; full-resolution pixels refine center and orientation.
    auto refined=refine(white,ignored,selected,int(selectedAngle),prediction,radius,check);
    if(!refined){assessment.ambiguous=true;return assessment;}
    refined->footprint=footprint(refined->point,refined->angle,white.size());
    // Check entire connected white regions so a template crop cannot hide attached bright components.
    ::cv::Mat labels;const int count=::cv::connectedComponents(white>0,labels);std::vector<bool> touched(count,false);
    for(int y=0;y<white.rows;++y)for(int x=0;x<white.cols;++x)if(refined->footprint.at<uchar>(y,x))touched[labels.at<int>(y,x)]=true;
    touched[0]=false;const auto tolerance=dilate(refined->footprint,3);int inside=0,outside=0;
    for(int y=0;y<white.rows;++y)for(int x=0;x<white.cols;++x)if(touched[labels.at<int>(y,x)]){
        if(tolerance.at<uchar>(y,x))++inside;else ++outside;
    }
    if(outside>.10*std::max(1,inside)){assessment.ambiguous=true;return assessment;}
    assessment.observation=std::move(refined);assessment.ambiguous=false;
    return assessment;
}

std::optional<PhaseResidual> ShapePhaseBackground::observe(const ::cv::Mat& gray,const ::cv::Mat& ignored,double time,
        const std::function<void()>& check,std::optional<PhaseReach> reach){
    if(references_.size()<3)return {};
    const bool local=reach.has_value() && !kernels_.empty();
    const auto key=signature(gray);std::vector<size_t> nearest;
    // Filter reference age before selecting nearest matches; recent frames must not consume both slots.
    std::vector<double> errors(references_.size());
    for(size_t i=0;i<references_.size();++i)if(time-references_[i].at>.9){
        nearest.push_back(i);errors[i]=distance(references_[i].key,key);
    }
    std::stable_sort(nearest.begin(),nearest.end(),[&](auto a,auto b){return errors[a]<errors[b];});
    std::set<size_t> selected;
    for(size_t n=0;n<std::min<size_t>(2,nearest.size());++n)for(const auto j:{int(nearest[n])-1,int(nearest[n])})
        if(j>=0 && j+1<int(references_.size()) && time-references_[j+1].at>.9)selected.insert(size_t(j));
    ::cv::Mat current;::cv::GaussianBlur(gray,current,{3,3},.6);current.convertTo(current,CV_32F);
    const int spacing=local?8:4;
    const auto sampledCurrent=stride(current,spacing),sampledIgnored=stride(ignored,spacing);
    struct Evaluation {PhaseResidual residual;::cv::Mat expected;};
    std::optional<Evaluation> best;
    for(const auto index:selected){
        check();const auto& a=references_[index];const auto& b=references_[index+1];
        auto found=std::find_if(pairs_.begin(),pairs_.end(),[&](const auto& p){return p.a==a.id && p.b==b.id && p.local==local;});
        if(found==pairs_.end()){
            // 粗光流只用于提出背景相位，最终残差仍须由全尺寸原像素独立核验。
            if(local && !coarseFlow_)coarseFlow_=::cv::DISOpticalFlow::create(::cv::DISOpticalFlow::PRESET_ULTRAFAST);
            auto& flow=local?coarseFlow_:flow_;
            Pair pair{a.id,b.id,local};flow->calc(a.image,b.image,pair.forward);check();flow->calc(b.image,a.image,pair.backward);
            pairs_.push_back(std::move(pair));if(pairs_.size()>8)pairs_.pop_front();found=std::prev(pairs_.end());
        }
        const auto forward=found->forward,backward=found->backward;
        ::cv::Mat blurredA,blurredB;::cv::GaussianBlur(a.image,blurredA,{3,3},.6);blurredA.convertTo(blurredA,CV_32F);
        ::cv::GaussianBlur(b.image,blurredB,{3,3},.6);blurredB.convertTo(blurredB,CV_32F);
        // Use uniformly sampled pixels for phase search and original full frames for the final residual.
        const auto evaluate=[&](int step,bool sampled)->std::optional<Evaluation>{
            const int strideBy=sampled?spacing:1;const ::cv::Size size((gray.cols+strideBy-1)/strideBy,(gray.rows+strideBy-1)/strideBy);
            const float fraction=step/40.f;::cv::Mat ax(size,CV_32F),ay(size,CV_32F),bx(size,CV_32F),by(size,CV_32F),valid(size,CV_8U);
            for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){const int sx=x*strideBy,sy=y*strideBy;
                const auto f=forward.at<::cv::Point2f>(sy,sx),r=backward.at<::cv::Point2f>(sy,sx);
                const float px=sx-f.x*fraction,py=sy-f.y*fraction,qx=sx-r.x*(1-fraction),qy=sy-r.y*(1-fraction);
                ax.at<float>(y,x)=px;ay.at<float>(y,x)=py;bx.at<float>(y,x)=qx;by.at<float>(y,x)=qy;
                valid.at<uchar>(y,x)=px>=4 && py>=4 && px<gray.cols-4 && py<gray.rows-4 && qx>=4 && qy>=4 && qx<gray.cols-4 && qy<gray.rows-4?255:0;
            }
            ::cv::Mat aa,bb,ma,mb;::cv::remap(sampled?blurredA:a.image,aa,ax,ay,::cv::INTER_LINEAR);
            ::cv::remap(sampled?blurredB:b.image,bb,bx,by,::cv::INTER_LINEAR);aa.convertTo(aa,CV_32F);bb.convertTo(bb,CV_32F);
            ::cv::remap(a.blocked,ma,ax,ay,::cv::INTER_NEAREST);::cv::remap(b.blocked,mb,bx,by,::cv::INTER_NEAREST);
            const ::cv::Mat good=valid&(ma==0)&(mb==0)&((sampled?sampledIgnored:ignored)==0);
            if(::cv::countNonZero(good)<.4*good.total())return {};
            ::cv::Mat expected=(1-fraction)*aa+fraction*bb,difference,blurred;
            if(sampled)blurred=expected;else ::cv::GaussianBlur(expected,blurred,{3,3},.6);
            ::cv::absdiff(sampled?sampledCurrent:current,blurred,difference);
            return Evaluation{{difference,good,median(difference,good)},expected};
        };
        double pairNoise=1e20;int bestStep=-1;
        for(int pass=0;pass<2;++pass){
            if(pass && bestStep<0)break;
            const int from=pass?std::max(0,bestStep-3):0,to=pass?std::min(40,bestStep+3):40,increment=pass?1:4;
            for(int step=from;step<=to;step+=increment){check();const auto sample=evaluate(step,true);
                if(sample && sample->residual.noise<pairNoise){pairNoise=sample->residual.noise;bestStep=step;}}
        }
        if(bestStep>=0){auto result=evaluate(bestStep,false);if(result && (!best || result->residual.noise<best->residual.noise))best=std::move(result);}
    }
    if(!best || best->residual.noise>10)return {};
    auto& residual=best->residual;
    ::cv::max(residual.signal-residual.noise*2.2-2,0,residual.signal);residual.signal.setTo(0,residual.visible==0);
    residual.local=local;
    if(local)refineReachable(gray,best->expected,residual,*reach,kernels_.front().inside.cols,check);
    else refineRefraction(gray,best->expected,residual,check);
    return std::move(residual);
}

std::optional<PhaseObservation> ShapePhaseBackground::fit(const PhaseResidual& input,const ::cv::Mat& ignored,double radius,
        ::cv::Point2f prediction,::cv::Point2f anchor,double age,const std::function<void()>& check)const{
    bool ambiguous=false;
    if(!input.refinedSignal.empty()){
        const auto refined=fitSignal(input.refinedSignal,input.refinedVisible,ignored,radius,prediction,anchor,age,ambiguous,check,input.local);
        // Distinct, qualified entities are ambiguous; do not fall back to a grayscale candidate.
        if(ambiguous)return {};
        if(refined)return refined;
    }
    const auto raw=fitSignal(input.signal,input.visible,ignored,radius,prediction,anchor,age,ambiguous,check,input.local);
    if(!raw || input.warpKnown.empty())return raw;
    // Unknown registration cannot disprove a candidate; known registration uses the same support requirements.
    ::cv::Mat available,ni,known;const ::cv::Mat measured=input.warpKnown&(ignored==0);
    measured.convertTo(available,CV_32F,1./255);
    ::cv::resize(available,available,{(input.signal.cols+1)/2,(input.signal.rows+1)/2},0,0,::cv::INTER_AREA);
    const auto& kernel=kernels_[size_t(std::lround(raw->angle/15))%kernels_.size()];
    ::cv::filter2D(available,ni,-1,kernel.inside,{-1,-1},0,::cv::BORDER_CONSTANT);
    ::cv::boxFilter(available,known,-1,kernel.inside.size(),{-1,-1},false,::cv::BORDER_CONSTANT);
    const ::cv::Point at(int(std::nearbyint(raw->point.x/2)),int(std::nearbyint(raw->point.y/2)));
    if(ni.at<float>(at)<kernel.ni*.25 || known.at<float>(at)<kernel.inside.total()*.4)return raw;
    return {};
}

std::optional<PhaseObservation> ShapePhaseBackground::fitSignal(const ::cv::Mat& signal,const ::cv::Mat& visible,
        const ::cv::Mat& ignored,double radius,::cv::Point2f prediction,::cv::Point2f anchor,double age,
        bool& ambiguous,const std::function<void()>& check,bool local)const{
    ambiguous=false;
    if(kernels_.empty())return {};
    const ::cv::Size size((signal.cols+1)/2,(signal.rows+1)/2);
    const ::cv::Mat mask=visible&(ignored==0);
    ::cv::Mat values,available;::cv::min(signal,12,values);values.setTo(0,mask==0);values/=12;
    // Zero unknown pixels before resizing so interpolation cannot create evidence.
    ::cv::resize(values,values,size,0,0,::cv::INTER_AREA);
    mask.convertTo(available,CV_32F,1./255);::cv::resize(available,available,size,0,0,::cv::INTER_AREA);
    ::cv::Mat best(size,CV_32F,::cv::Scalar(-1e9)),angles=::cv::Mat::zeros(size,CV_32F);
    ::cv::Mat supported=::cv::Mat::zeros(size,CV_8U);
    ::cv::Mat total,known;::cv::boxFilter(values,total,-1,kernels_.front().inside.size(),{-1,-1},false,::cv::BORDER_CONSTANT);
    ::cv::boxFilter(available,known,-1,kernels_.front().inside.size(),{-1,-1},false,::cv::BORDER_CONSTANT);
    const double reach=radius*.6+signal.cols*.3*std::max(0.,age),variance=2*std::pow(std::max(radius,reach*.7),2);
    ::cv::Rect search({},size);
    ::cv::Mat prefix;
    if(local){
        // 可达边界外的一圈邻点仍参与峰值判定，避免在截断处制造峰值。
        const int half=int(std::min<double>(std::max(size.width,size.height),std::ceil(reach/2)))+2;
        const ::cv::Point mid(int(anchor.x/2),int(anchor.y/2));
        search&=::cv::Rect(mid.x-half,mid.y-half,2*half+1,2*half+1);
        if(search.empty())return {};
        const int pad=kernels_.front().inside.cols/2;
        // 已知面积与实际残差分别累加，边界外两者都为零。
        prefix=::cv::Mat::zeros(size.height+2*pad,size.width+2*pad+1,CV_32FC2);
        for(int y=0;y<size.height;++y){
            auto* row=prefix.ptr<::cv::Vec2f>(y+pad);
            const auto *a=available.ptr<float>(y),*v=values.ptr<float>(y);
            for(int x=0;x<size.width;++x)row[pad+x+1]=row[pad+x]+::cv::Vec2f(a[x],v[x]);
            std::fill_n(row+pad+size.width+1,pad,row[pad+size.width]);
        }
    }
    for(size_t i=0;i<kernels_.size();++i){check();const auto& k=kernels_[i];::cv::Mat ni,positive;
        if(local){
            ::cv::Mat sums=::cv::Mat::zeros(search.size(),CV_32FC2);
            for(int y=0;y<search.height;++y){
                auto* out=sums.ptr<::cv::Vec2f>(y);
                for(const auto& run:k.runs){
                    const auto* row=prefix.ptr<::cv::Vec2f>(search.y+y+run.y)+search.x;
                    for(int x=0;x<search.width;++x)out[x]+=row[x+run.end]-row[x+run.begin];
                }
            }
            ::cv::extractChannel(sums,ni,0);
            ::cv::extractChannel(sums,positive,1);
        }else{
            ::cv::filter2D(available,ni,-1,k.inside,{-1,-1},0,::cv::BORDER_CONSTANT);
            ::cv::filter2D(values,positive,-1,k.inside,{-1,-1},0,::cv::BORDER_CONSTANT);
        }
        for(int y=search.y;y<search.br().y;++y)for(int x=search.x;x<search.br().x;++x){
            const float n=ni.at<float>(y-search.y,x-search.x),p=positive.at<float>(y-search.y,x-search.x);
            if(n<k.ni*.25 || known.at<float>(y,x)<k.inside.total()*.4)continue;
            // Visible-region Dice penalizes unexplained foreground and missing support inside the template.
            const float score=2*p/std::max(n+total.at<float>(y,x),1.f);
            if(score>best.at<float>(y,x)){best.at<float>(y,x)=score;angles.at<float>(y,x)=float(i*15);supported.at<uchar>(y,x)=p>=k.ni*.25?255:0;}}
    }
    // Known low-support neighbors still define the score envelope; deleting them would create false peaks.
    ::cv::Mat maxima;::cv::dilate(best,maxima,::cv::Mat::ones(3,3,CV_8U));
    double maximum=0;::cv::Point selected;
    for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){const float score=best.at<float>(y,x);const ::cv::Point2f point(float(x*2),float(y*2));
        if(!supported.at<uchar>(y,x) || score<=.45 || score<maxima.at<float>(y,x) || (point-anchor).dot(point-anchor)>reach*reach)continue;
        const auto delta=point-prediction;const double response=score*std::exp(-delta.dot(delta)/variance);
        if(response>maximum){maximum=response;selected={x,y};}}
    if(maximum<=0)return {};
    // Each competing entity must independently satisfy the same candidate requirements.
    const auto& chosen=kernels_[size_t(std::lround(angles.at<float>(selected)/15))%kernels_.size()].inside;
    for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){
        if(x==selected.x && y==selected.y)continue;
        const float score=best.at<float>(y,x);const ::cv::Point2f point(float(x*2),float(y*2));
        if(!supported.at<uchar>(y,x) || score<=.45 || score<=.70*best.at<float>(selected)
                || score<maxima.at<float>(y,x) || (point-anchor).dot(point-anchor)>reach*reach)continue;
        const auto& rival=kernels_[size_t(std::lround(angles.at<float>(y,x)/15))%kernels_.size()].inside;
        if(!entitiesOverlap(chosen,selected,rival,{x,y})){ambiguous=true;return {};}
    }
    return PhaseObservation{{float(selected.x*2),float(selected.y*2)},best.at<float>(selected),angles.at<float>(selected)};
}
} // namespace shapetrail::detail
