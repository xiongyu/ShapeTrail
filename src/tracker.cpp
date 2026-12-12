#include <shapetrail/tracker.hpp>
#include "background.hpp"
#include "motion.hpp"
#include "random.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace shapetrail {
namespace {
using Point=::cv::Point2f;
float length(Point p){return std::sqrt(p.dot(p));}
::cv::Point rounded(Point p){return {int(std::nearbyint(p.x)),int(std::nearbyint(p.y))};}
void border(::cv::Mat& m,int n){m.rowRange(0,n)=0;m.rowRange(m.rows-n,m.rows)=0;m.colRange(0,n)=0;m.colRange(m.cols-n,m.cols)=0;}
::cv::Mat floating(const ::cv::Mat& m){::cv::Mat out;m.convertTo(out,CV_32F);return out;}
std::optional<::cv::Mat> align(const ::cv::Mat& source,const ::cv::Mat& current,const ::cv::Mat& sourceIgnore,const ::cv::Mat& currentIgnore){
    ::cv::Mat valid=~sourceIgnore;border(valid,6);std::vector<Point> points,next;
    ::cv::goodFeaturesToTrack(source,points,450,.015,8,valid);if(points.size()<12)return {};
    std::vector<uchar> status;std::vector<float> errors;
    ::cv::calcOpticalFlowPyrLK(source,current,points,next,status,errors,{25,25},3,{::cv::TermCriteria::COUNT|::cv::TermCriteria::EPS,25,.02});
    std::vector<Point> p,q;
    for(size_t i=0;i<points.size();++i){if(!status[i] || !std::isfinite(next[i].x) || !std::isfinite(next[i].y))continue;const auto at=rounded(next[i]);
        if(at.x<0 || at.y<0 || at.x>=current.cols || at.y>=current.rows || currentIgnore.at<uchar>(at))continue;p.push_back(points[i]);q.push_back(next[i]);}
    if(p.size()<12)return {};::cv::Mat inliers,transform=::cv::estimateAffinePartial2D(p,q,inliers,::cv::RANSAC,1.2,400);
    if(transform.empty() || ::cv::countNonZero(inliers)<10 || double(::cv::countNonZero(inliers))/inliers.total()<.35)return {};
    const auto scale=std::hypot(transform.at<double>(0,0),transform.at<double>(0,1));if(!(scale>.96 && scale<1.04))return {};
    transform.convertTo(transform,CV_32F);return transform;
}
struct Residual {::cv::Mat signal,visible;double noise=0;};
Residual residual(const ::cv::Mat& aligned,const ::cv::Mat& current,::cv::Mat good,double sigma,bool positive=false){
    ::cv::Mat a,b,diff;::cv::GaussianBlur(aligned,a,{3,3},sigma);::cv::GaussianBlur(current,b,{3,3},sigma);
    ::cv::absdiff(floating(a),floating(b),diff);const auto noise=detail::median(diff,good);
    const ::cv::Mat evidence=positive?floating(b)-floating(a):diff;
    ::cv::Mat signal;::cv::max(evidence-noise*2.2-2,0,signal);signal.setTo(0,good==0);return {signal,good,noise};
}
Residual warpedResidual(const ::cv::Mat& ref,const ::cv::Mat& gray,const ::cv::Mat& warp,const ::cv::Mat& refIgnore,const ::cv::Mat& ignore){
    ::cv::Mat aligned,valid,invalid;::cv::warpAffine(ref,aligned,warp,gray.size(),::cv::INTER_LINEAR);
    ::cv::warpAffine(::cv::Mat(ref.size(),CV_8U,::cv::Scalar(255)),valid,warp,gray.size(),::cv::INTER_NEAREST);
    ::cv::warpAffine(refIgnore,invalid,warp,gray.size(),::cv::INTER_NEAREST);invalid|=ignore;::cv::erode(valid,valid,::cv::Mat::ones(7,7,CV_8U));
    ::cv::Mat good=(valid>0)&(invalid==0);border(good,5);return residual(aligned,gray,good,.65);
}
struct White {Point point;::cv::Mat shape;};
::cv::Mat whiteTemplate(const ::cv::Mat& white,Point center){
    const auto box=::cv::boundingRect(white);int side=int(std::ceil(std::hypot(box.width,box.height)))+10;if(side%2==0)++side;
    ::cv::Mat crop,model;::cv::getRectSubPix(white,{side,side},center,crop);const ::cv::Mat binary=crop>127;binary.convertTo(model,CV_32F,1./255);return model;
}
}
struct Tracker::Impl {
    ::cv::Rect roi;::cv::Size size;double scale;bool centerLock;
    ::cv::Ptr<::cv::DISOpticalFlow> flow=::cv::DISOpticalFlow::create(::cv::DISOpticalFlow::PRESET_MEDIUM);
    ::cv::Mat previous,previousMask,lastWhiteMask,shortVisible,longVisible,inner,outer,kernel,innerPixels,outerPixels;
    std::array<::cv::Mat,2> spectra;
    ::cv::Size fftSize;int kernelRadius=0,innerTotal=0,outerTotal=0;
    std::optional<Point> center,candidate,recoveryCandidate;
    std::optional<double> previousTime,lastObserved,lastWhiteTime,missingSince,candidateTime,recoveryTime;
    Point velocity{},pose{};double radius=30,area=0,lastAngle=0;bool model=false,transparent=false,recovering=false;
    int misses=0;std::string candidateSource="motion",reason;bool hardRejected=false,depleted=false;
    struct History {double at;Point pose;::cv::Mat gray,mask;};
    std::deque<History> history;
    std::deque<std::pair<double,Point>> trajectory;
    std::optional<std::pair<double,Point>> trusted;
    GateEvidence gate;
    std::unique_ptr<detail::CircleBackground> circle;
    std::unique_ptr<detail::ShapePhaseBackground> generic;
    std::unique_ptr<detail::ShapePhaseBackground> squarePhase;
    bool interrupted=false;
    bool measuredTrack=false;
    double previousMean=0,previousContrast=0;
    enum class Evidence { White, Contour, Motion };
    Evidence pendingEvidence=Evidence::White;
    std::unique_ptr<detail::WhiteShape> whiteGeometry;
    bool backgroundObserved=false;
    struct BackgroundSeed {Point point,velocity;double at;};
    std::optional<BackgroundSeed> backgroundSeed;
    struct Particle {Point position,velocity;};
    std::vector<Particle> particles;std::vector<double> weights;double beliefAt=0;
    detail::ShapeRandom random;
    Impl(::cv::Rect r,bool locked):roi(r),scale(std::min(1.,480./std::max(1,r.width))),centerLock(locked){
        size={int(std::nearbyint(r.width*scale)),int(std::nearbyint(r.height*scale))};
        if(r.width<64 || r.height<64 || r.x<0 || r.y<0)throw std::invalid_argument("Invalid image-analysis region");
    }
    std::optional<Point> predict(double time)const {return center?std::optional<Point>(*center+velocity*float(std::min(.35,lastObserved?std::max(0.,time-*lastObserved):0.))):std::nullopt;}
    void clearCandidate(){candidate.reset();candidateTime.reset();}
    void recovery(){
        previous.release();previousMask.release();previousTime.reset();history.clear();clearCandidate();velocity={};pose={};lastObserved.reset();
        lastWhiteTime.reset();lastWhiteMask.release();missingSince.reset();misses=0;recovering=model;recoveryCandidate.reset();recoveryTime.reset();
        flow=::cv::DISOpticalFlow::create(::cv::DISOpticalFlow::PRESET_MEDIUM);
        if(generic)generic->clearHistory();
        if(squarePhase)squarePhase->clearHistory();
        measuredTrack=false;
        previousContrast=0;
    }
    bool reachable(Point point,double time){
        bool passed=std::isfinite(point.x)&&std::isfinite(point.y)&&std::isfinite(time)&&time>=0;
        if(passed && trusted){
            const double age=time-trusted->first, slack=radius*.6,speed=size.width*.3;
            // Expand center-measurement tolerance over 100 ms of source time rather than granting it every frame.
            const auto tolerance=[slack](double elapsed){return slack*std::clamp(elapsed/.1,0.,1.);};
            // After a square-background handoff, elapsed time must not permit a jump to unrelated motion.
            // General shapes retain their recovery budget; a global 350 ms limit can prevent recovery.
            const double budget=backgroundObserved && circle && circle->square()?std::clamp(age,0.,.35):std::max(0.,age);
            const double distance=length(point-trusted->second),slackNow=tolerance(age),limit=slackNow+speed*budget;
            gate.distance=distance;gate.limit=limit;gate.maxSpeed=speed;gate.slack=slackNow;gate.budgetSeconds=budget;
            passed=age>0 && distance<=limit+1e-6;
            for(const auto& [at,prior]:trajectory)if(time-at>0 && time-at<=1 && length(point-prior)>tolerance(time-at)+speed*(time-at)+1e-6)passed=false;
        }
        if(trusted || !passed)gate.passed=passed;
        if(!passed){hardRejected=true;clearCandidate();recoveryCandidate.reset();recoveryTime.reset();reason="Candidate exceeds the confirmed position motion envelope";}
        return passed;
    }
    bool confirm(Point observed,double time,double dt,const std::string& source="motion"){
        if(!reachable(observed,time))return false;
        const bool irregular=source.starts_with("generic-");
        const auto prediction=predict(time);const auto reach=std::max(.75*radius,12.)+length(velocity)*(irregular?dt:std::min(dt,.2))+(irregular?size.width*.3*.25*dt:0.);
        if(!recovering && prediction && length(observed-*prediction)>reach){
            const bool confirmed=candidate && candidateSource==source && time-*candidateTime>0 && time-*candidateTime<=(irregular?1.:.25)
                && length(observed-*candidate)<=std::max(.5*radius,8.)+(irregular?size.width*.3*(time-*candidateTime):0.);
            if(!confirmed){candidate=observed;candidateTime=time;candidateSource=source;reason="Distant candidate requires consecutive observations";return false;}
        }
        clearCandidate();return true;
    }
    std::optional<White> white(const ::cv::Mat& mask,const ::cv::Mat& ignore,std::optional<Point> expected){
        std::vector<std::vector<::cv::Point>> contours;std::vector<::cv::Vec4i> hierarchy;
        ::cv::findContours(mask,contours,hierarchy,::cv::RETR_CCOMP,::cv::CHAIN_APPROX_SIMPLE);
        double best=-1;int selected=-1;Point point;
        for(size_t i=0;i<contours.size();++i){if(hierarchy[i][3]!=-1)continue;const auto rect=::cv::boundingRect(contours[i]);const auto mass=::cv::contourArea(contours[i]);
            if(!(mass>.002*mask.total() && mass<.12*mask.total() && std::min(rect.width,rect.height)>8))continue;
            if(model && !(mass>.72*area && mass<1.35*area))continue;
            if(rect.x<3 || rect.y<3 || rect.br().x>size.width-3 || rect.br().y>size.height-3)continue;
            const double fill=mass/rect.area(),aspect=double(rect.width)/rect.height;
            if(fill<(centerLock?.30:.43) || aspect<=.35 || aspect>=2.7)continue;
            const auto moments=::cv::moments(contours[i]);Point p(float(moments.m10/std::max(1.,moments.m00)),float(moments.m01/std::max(1.,moments.m00)));
            if(centerLock && !model && !(p.x>=.35*size.width && p.x<=.65*size.width && p.y>=.4*size.height && p.y<=.6*size.height))continue;
            double score=mass*fill;const auto anchor=expected?expected:center;
            if(anchor){if(length(p-*anchor)>std::max(radius*1.5,20.))continue;score*=std::exp(-std::pow(length(p-*anchor),2)/(2*std::pow(std::max(radius,15.),2)));}
            else score*=std::exp(-std::pow(length(p-Point(size.width/2.f,size.height/2.f)),2)/(2*std::pow(size.height*.3,2)));
            if(score>best){best=score;selected=int(i);point=p;}
        }
        if(selected<0)return {};::cv::Mat filled=::cv::Mat::zeros(size,CV_8U);::cv::drawContours(filled,contours,selected,255,::cv::FILLED);
        filled.setTo(0,(mask==0)&(ignore==0));return White{point,filled};
    }
    bool interference(const ::cv::Mat& mask,const ::cv::Mat& ignore,double time){
        if(!lastWhiteTime || time-*lastWhiteTime>.75)return false;const auto shift=velocity*float(std::min(.2,std::max(0.,time-*lastWhiteTime)));
        ::cv::Mat expected;::cv::Mat warp=(::cv::Mat_<float>(2,3)<<1,0,shift.x,0,1,shift.y);
        ::cv::warpAffine(lastWhiteMask,expected,warp,size,::cv::INTER_NEAREST);const ::cv::Mat support=(expected>0)&(ignore==0);
        const auto available=::cv::countNonZero(support);return available>=.5*area && ::cv::countNonZero((mask>0)&support)>=.65*available;
    }
    Residual shortResidual(const ::cv::Mat& gray,const ::cv::Mat& transient,bool positive=false){
        ::cv::Mat optical,mx(size,CV_32F),my(size,CV_32F);flow->calc(gray,previous,optical);
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){const auto p=optical.at<::cv::Point2f>(y,x);mx.at<float>(y,x)=x+p.x;my.at<float>(y,x)=y+p.y;}
        ::cv::Mat aligned,blocked;::cv::remap(previous,aligned,mx,my,::cv::INTER_LINEAR);::cv::remap(previousMask,blocked,mx,my,::cv::INTER_NEAREST);
        // Optical flow cannot relocate an unknown white footprint and thereby create positive evidence.
        if(positive)blocked|=previousMask;
        blocked=detail::dilate(blocked|transient,5);::cv::Mat good=(blocked==0)&(mx>=4)&(my>=4)&(mx<size.width-4)&(my<size.height-4);
        shortVisible=good;return residual(aligned,gray,good,.6,positive);
    }
    void buildKernel(){
        const int r=std::max(8,int(std::nearbyint(radius*1.2)));if(r==kernelRadius)return;kernelRadius=r;
        const int side=r*4+1;innerPixels=::cv::Mat::zeros(side,side,CV_32F);outerPixels=innerPixels.clone();
        for(int y=0;y<side;++y)for(int x=0;x<side;++x){const auto d=std::hypot(x-side/2,y-side/2);innerPixels.at<float>(y,x)=float(d>=r*.7 && d<=r*1.1);outerPixels.at<float>(y,x)=float(d>r*1.25 && d<r*1.9);}
        innerTotal=::cv::countNonZero(innerPixels);outerTotal=::cv::countNonZero(outerPixels);inner=innerPixels/innerTotal;outer=outerPixels/outerTotal;kernel=inner-.65*outer;
        fftSize={::cv::getOptimalDFTSize(size.width+side-1),::cv::getOptimalDFTSize(size.height+side-1)};
        int i=0;for(const auto& k:{innerPixels,outerPixels}){::cv::Mat padded=::cv::Mat::zeros(fftSize,CV_32F),flipped;::cv::flip(k,flipped,-1);flipped.copyTo(padded(::cv::Rect(0,0,side,side)));::cv::dft(padded,spectra[i++],::cv::DFT_COMPLEX_OUTPUT);}
    }
    ::cv::Mat score(const ::cv::Mat& values,const ::cv::Mat& visibleMask,const ::cv::Mat& ignore){
        const ::cv::Mat mask=visibleMask&(ignore==0);if(!::cv::countNonZero(values) || !::cv::countNonZero(mask))return ::cv::Mat::zeros(size,CV_32F);
        const ::cv::Mat visible=floating(mask)/255;::cv::Mat clipped;::cv::min(values,80,clipped);
        ::cv::Mat response,positive,negative;::cv::filter2D(clipped,response,-1,kernel);const auto validValues=clipped.mul(visible);
        ::cv::filter2D(validValues,positive,-1,inner,{-1,-1},0,::cv::BORDER_CONSTANT);::cv::filter2D(validValues,negative,-1,outer,{-1,-1},0,::cv::BORDER_CONSTANT);
        ::cv::Mat padded=::cv::Mat::zeros(fftSize,CV_32F),spectrum;visible.copyTo(padded(::cv::Rect(0,0,size.width,size.height)));::cv::dft(padded,spectrum,::cv::DFT_COMPLEX_OUTPUT);
        std::array<::cv::Mat,2> counts;for(int i=0;i<2;++i){::cv::Mat product,full;::cv::mulSpectrums(spectrum,spectra[i],product,0);::cv::idft(product,full,::cv::DFT_SCALE|::cv::DFT_REAL_OUTPUT);counts[i]=full(::cv::Rect(kernel.cols/2,kernel.rows/2,size.width,size.height)).clone();}
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){const int ni=int(std::nearbyint(counts[0].at<float>(y,x))),no=int(std::nearbyint(counts[1].at<float>(y,x)));
            if(ni*2<innerTotal || no*2<outerTotal)response.at<float>(y,x)=0;
            else if(ni<innerTotal || no<outerTotal)response.at<float>(y,x)=positive.at<float>(y,x)/(float(std::max(ni,1))/innerTotal)-.65f*negative.at<float>(y,x)/(float(std::max(no,1))/outerTotal);}
        return response;
    }
    std::optional<Point> track(const ::cv::Mat& shortSignal,const ::cv::Mat& longSignal,const ::cv::Mat& ignore,double dt,double time,double& confidence,double& strength,bool irregular=false,bool latentOnly=false,std::optional<Point>* imageCandidate=nullptr){
        buildKernel();const auto s=score(shortSignal,shortVisible,ignore),l=score(longSignal,longVisible,ignore);
        ::cv::Mat positiveLong,positiveShort,mixed,z;::cv::max(l,0,positiveLong);::cv::max(s,0,positiveShort);
        positiveLong*=.3;positiveShort=positiveShort*.4+.5;::cv::min(positiveLong,positiveShort,mixed);mixed+=s;
        const auto valid=mixed(::cv::Rect(15,15,size.width-30,size.height-30));const auto baseline=detail::median(valid);
        ::cv::Mat deviation;::cv::absdiff(valid,baseline,deviation);const double spread=std::max(.6,detail::median(deviation)*1.4826);
        ::cv::max((mixed-baseline)/spread,0,z);::cv::min(z,12,z);
        constexpr int count=4096;const float speed=size.width*.30f;
        if(particles.empty()){
            particles.resize(count);weights.assign(count,1./count);
            for(auto& p:particles){p.position.x=float(center->x+random.normal()*std::max(3.,radius*.2));p.position.y=float(center->y+random.normal()*std::max(3.,radius*.2));}
            for(auto& p:particles){p.velocity.x=float(velocity.x+random.normal()*speed*.25);p.velocity.y=float(velocity.y+random.normal()*speed*.25);}
            beliefAt=trusted?trusted->first:lastWhiteTime.value_or(time);
        }
        const double age=std::clamp(time-beliefAt,0.,1.);
        for(auto& p:particles){p.velocity.x=float(p.velocity.x+random.normal()*speed*.5*std::sqrt(age));p.velocity.y=float(p.velocity.y+random.normal()*speed*.5*std::sqrt(age));p.velocity*=std::min(1.f,speed/std::max(length(p.velocity),1e-6f));p.position+=p.velocity*float(age);}
        for(auto& p:particles){p.position.x=float(p.position.x+random.normal()*std::sqrt(age)*2);p.position.y=float(p.position.y+random.normal()*std::sqrt(age)*2);}
        std::array<::cv::Point,count> indices;std::array<bool,count> insideFrame;double total=0;
        for(int i=0;i<count;++i){auto p=rounded(particles[i].position);const bool inside=p.x>=0 && p.x<size.width && p.y>=0 && p.y<size.height;p.x=std::clamp(p.x,0,size.width-1);p.y=std::clamp(p.y,0,size.height-1);indices[i]=p;
            insideFrame[i]=inside;
            weights[i]*=inside?std::exp(std::min(z.at<float>(p),8.f)*.40*std::min(1.,std::max(0.,dt)/.1)):0.;total+=weights[i];}
        if(!std::isfinite(total) || total<=1e-30){particles.clear();weights.clear();beliefAt=0;
            if(latentOnly)return {};
            clearCandidate();recoveryCandidate.reset();recoveryTime.reset();depleted=true;reason="Motion hypotheses exhausted; awaiting an observation";return {};}
        std::vector<double> histogram(size.area(),0);double square=0;detail::MotionSampleSupport sampleSupport;
        for(int i=0;i<count;++i){weights[i]/=total;square+=weights[i]*weights[i];histogram[indices[i].y*size.width+indices[i].x]+=weights[i];
            if(!latentOnly)sampleSupport.include(particles[i].position,weights[i],insideFrame[i]);}
        ::cv::Mat posterior(size,CV_32F);for(int i=0;i<size.area();++i)posterior.ptr<float>()[i]=float(histogram[i]);::cv::GaussianBlur(posterior,posterior,{0,0},detail::MotionSampleSupport::sigma);beliefAt=time;
        if(1./square<count*.5){const auto old=particles;std::vector<double> cumulative(count);std::partial_sum(weights.begin(),weights.end(),cumulative.begin());const auto offset=random.uniform();
            for(int i=0;i<count;++i){const auto n=std::lower_bound(cumulative.begin(),cumulative.end(),(offset+i)/count)-cumulative.begin();particles[i]=old[std::min<size_t>(size_t(n),count-1)];weights[i]=1./count;}}
        // During white-shape ambiguity, update latent motion without changing confirmed position or phase.
        if(latentOnly)return {};
        const double floor=irregular?3.6:2.4;
        posterior.setTo(0,(mixed<floor)|(z<3.));const int spacing=std::max(3,int(std::nearbyint(radius*.5)));::cv::Mat dilated;::cv::dilate(mixed,dilated,::cv::Mat::ones(spacing*2+1,spacing*2+1,CV_8U));
        const ::cv::Mat peaks=mixed>=dilated;::cv::Point mode;::cv::minMaxLoc(posterior,nullptr,nullptr,nullptr,&mode);::cv::Mat selection=::cv::Mat::zeros(size,CV_32F);
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x)if(peaks.at<uchar>(y,x) && (x-mode.x)*(x-mode.x)+(y-mode.y)*(y-mode.y)<=radius*radius)selection.at<float>(y,x)=posterior.at<float>(y,x);
        double peak;::cv::Point loc;::cv::minMaxLoc(selection,nullptr,&peak,nullptr,&loc);strength=mixed.at<float>(loc);const auto significance=z.at<float>(loc);
        if(peak<=0 || strength<floor || significance<3){clearCandidate();return {};}
        const auto nearest=sampleSupport.nearest(Point(float(loc.x),float(loc.y)));
        if(std::isfinite(nearest))gate.motionNearestParticleDistance=nearest;
        if(nearest>3*detail::MotionSampleSupport::sigma){
            clearCandidate();gate.candidateReason="motion-unsupported-peak";reason="Response peak lacks actual motion-sample support";return {};}
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){if(!peaks.at<uchar>(y,x))continue;
            const double distance=(x-loc.x)*(x-loc.x)+(y-loc.y)*(y-loc.y),modeDistance=(x-mode.x)*(x-mode.x)+(y-mode.y)*(y-mode.y);
            if((distance>radius*radius && distance<=6.25*radius*radius && mixed.at<float>(y,x)>2*strength) || (modeDistance>radius*radius && posterior.at<float>(y,x)>peak)){
                clearCandidate();reason="Multiple motion locations remain ambiguous";return {};}}
        const Point observed(float(loc.x),float(loc.y));if(imageCandidate)*imageCandidate=observed;
        if(!confirm(observed,time,dt,irregular?"generic-motion":"motion"))return {};confidence=std::clamp((significance-2.)/8.,.3,.94);return observed;
    }
    TrackingResult process(const ::cv::Mat& frame,double time,const FrameMasks& masks,const std::function<void()>& check){
        check();if(frame.type()!=CV_8UC3 || (roi&::cv::Rect(0,0,frame.cols,frame.rows))!=roi || !std::isfinite(time) || time<0)throw std::invalid_argument("Invalid image or source timestamp");
        ::cv::Mat image,gray,hsv;::cv::resize(frame(roi),image,size,0,0,::cv::INTER_AREA);::cv::cvtColor(image,gray,::cv::COLOR_BGR2GRAY);::cv::cvtColor(image,hsv,::cv::COLOR_BGR2HSV);
        const auto mask=[&](const ::cv::Mat& input){
            if(input.empty())return ::cv::Mat(size,CV_8U,::cv::Scalar(0));
            if(input.type()!=CV_8UC1 || input.size()!=size)throw std::invalid_argument("Invalid mask type or processing-canvas dimensions");
            return ::cv::Mat(input!=0);
        };
        const auto ignore=mask(masks.observation),transient=mask(masks.background),whiteIgnore=mask(masks.initialization);
        ::cv::Mat whiteMask;::cv::inRange(hsv,::cv::Scalar(0,0,225),::cv::Scalar(179,38,255),whiteMask);whiteMask.setTo(0,whiteIgnore);::cv::morphologyEx(whiteMask,whiteMask,::cv::MORPH_CLOSE,::cv::Mat::ones(3,3,CV_8U));
        double dt=previousTime?std::max(.005,time-*previousTime):.1;if(previousTime && (time<=*previousTime || dt>1)){recovery();dt=.1;}
        hardRejected=false;depleted=false;reason.clear();gate={};
        // A current image-supported candidate remains unknown to background learning until confirmed.
        std::optional<Point> historyCandidate;::cv::Mat candidateFootprint;
        if(trusted){gate.trustedAnchorPoint=trusted->second;gate.trustedAnchorAt=trusted->first;gate.trustedAnchorAge=time-trusted->first;}
        TrackingResult result;result.gate=gate;::cv::Scalar mean,sd;::cv::meanStdDev(gray,mean,sd);::cv::Mat saturation;::cv::extractChannel(hsv,saturation,1);
        const bool washed=double(::cv::countNonZero(saturation<45))/saturation.total()>.85 && mean[0]>180;
        const bool fading=model && previousContrast>0 && std::abs(mean[0]-previousMean)>32
            && sd[0]<previousContrast*.8;
        const auto excluded=[](const ::cv::Mat& m){return m.at<uchar>(0,0) && std::size_t(::cv::countNonZero(m))==m.total();};
        const bool fullyMasked=excluded(ignore) && excluded(whiteIgnore) && excluded(transient);
        if(washed || fading || fullyMasked || sd[0]<=15 || mean[0]<=25){
            // 单帧闪白也会打断光流。保留模板与可信锚，撤销中断前的所有待确认点。
            clearCandidate();recoveryCandidate.reset();recoveryTime.reset();
            if(model){
                interrupted=true;recovering=true;previous.release();previousMask.release();
                particles.clear();weights.clear();missingSince.reset();misses=0;
            }
            result.state=model?"OCCLUDED":"SEARCHING";result.reason="Image is temporarily unobservable; retaining target identity";
            result.transparent=transparent;result.recovering=recovering;return result;
        }
        previousMean=mean[0];previousContrast=sd[0];
        const auto predicted=predict(time);
        // 白形接连中断时，上一次刚重建的速度不能把身份搜索推离最后的实测白形。
        const auto whitePrior=recovering && lastWhiteTime && lastWhiteTime==lastObserved?center:predicted;
        auto whiteFound=transparent?std::optional<White>{}:white(whiteMask,whiteIgnore,whitePrior);
        std::optional<detail::WhiteObservation> fittedWhite;bool shapeAmbiguity=false;
        if(whiteGeometry && whitePrior){
            // Keep the geometry of a valid complete contour even when an exclusion mask overlaps it.
            const bool different=whiteFound && !circle && !whiteGeometry->agrees(whiteFound->shape,whiteFound->point);
            if(!whiteFound || different){
                auto assessment=whiteGeometry->observe(whiteMask,whiteIgnore,*whitePrior,radius,lastAngle,check);
                fittedWhite=std::move(assessment.observation);shapeAmbiguity=assessment.ambiguous;
                if(fittedWhite)whiteFound=White{fittedWhite->point,fittedWhite->footprint};else if(different)whiteFound.reset();
            }
        }
        std::optional<Point> observed;::cv::Mat shapeMask;bool interfered=false,dominantWhiteInterference=false;std::optional<double> observedAngle;
        if(whiteFound){clearCandidate();observed=whiteFound->point;shapeMask=whiteFound->shape;result.state="LOCKED";result.confidence=.98;result.reason="White-entity observation";}
        else{
            // Dominant white coverage blocks motion; local white ambiguity suppresses published observations.
            dominantWhiteInterference=!transparent && interference(whiteMask,whiteIgnore,time);
            interfered=shapeAmbiguity || dominantWhiteInterference;
            if(interfered){misses=0;missingSince.reset();result.state="OCCLUDED";result.reason="White contour is ambiguous; retaining template";}
            else{++misses;if(!missingSince)missingSince=time;if(model && misses>=3 && time-*missingSince>=.35)transparent=true;}}
        ::cv::Mat shortSignal=::cv::Mat::zeros(size,CV_32F),longSignal=shortSignal.clone();longVisible=::cv::Mat::zeros(size,CV_8U);
        std::optional<detail::CircleObservation> circleFound;
        bool phaseObserved=false;
        auto* measured=generic?generic.get():squarePhase.get();
        detail::ShapePhaseBackground::Match match;
        if(!whiteFound && !recovering && measuredTrack && trusted && time-trusted->first>.35){
            // 上一帧的远距候选已通过图像和位移检查。跨入恢复态时只算一次，
            // 仍须由本帧独立确认。闪白、缺帧或其他来源的候选不能带入。
            if(candidate && previousTime && candidateTime==previousTime &&
                    (candidateSource=="generic-background" || candidateSource=="circle")){
                recoveryCandidate=candidate;recoveryTime=candidateTime;pendingEvidence=Evidence::Contour;
            }
            clearCandidate();recovering=true;
        }
        if(interrupted && measured && !whiteFound && !interfered && trusted && predicted){
            match=measured->matchMeasured(gray,transient|ignore,time,radius,*predicted,trusted->second,time-trusted->first,check);
        }
        const bool repeatMode=match.ambiguous || match.observation.has_value();
        const bool backgroundMode=!repeatMode && !whiteFound && !interfered && circle && circle->recurring();
        const bool squareMode=backgroundMode && circle->square();
        if(backgroundMode)circleFound=circle->observe(gray,transient|ignore,radius,backgroundObserved);
        if(repeatMode){
            result.state="LOST";
            result.reason="Competing contours against measured backgrounds";
            if(const auto& proposal=match.observation){
                result.strength=proposal->support;gate.candidateReason="measured-background";
                historyCandidate=proposal->point;candidateFootprint=measured->entityFootprint(proposal->point,proposal->angle,size);
                if(confirm(proposal->point,time,dt,squarePhase?"circle":"generic-background")){
                    observed=proposal->point;observedAngle=proposal->angle;
                    if(squarePhase)circleFound=detail::CircleObservation{proposal->point,proposal->support};
                    else phaseObserved=true;
                    result.confidence=std::min(.94,proposal->support);result.state="TRACKING";
                    result.reason="Contour observed against a measured recurring background";
                }
            }else clearCandidate();
        }else if(circleFound){result.strength=circleFound->support;if(confirm(circleFound->point,time,dt,"circle")){observed=circleFound->point;result.confidence=std::min(.94,circleFound->support);result.state="TRACKING";result.reason=squareMode?"Square background-refraction observation":"Circular background-refraction observation";}
            if(!observed)result.state=lastObserved && time-*lastObserved<.35?"PREDICTED":"LOST";
        }else if(squareMode && backgroundObserved){
            // Use motion until background handoff; afterward, weak motion peaks cannot replace that model.
            clearCandidate();result.state="LOST";result.reason="Square-background contour is not established";
        }else if(interrupted && measured && interfered){
            clearCandidate();
        }else if(generic && measuredTrack && match.matched && !recovering){
            // 连续跟踪时同相原图已匹配，缺乏实体支持便等待。恢复时允许独立背景对再核验。
            clearCandidate();result.state="LOST";result.reason="Measured background does not support a contour";
        }else if(generic && !whiteFound && !dominantWhiteInterference && (interrupted || !previous.empty())){
            std::optional<detail::PhaseReach> reach;
            if(measuredTrack && trusted)reach=detail::PhaseReach{trusted->second,radius,time-trusted->first};
            const auto phase=generic->observe(gray,transient,time,check,reach);
            if(phase && !interfered){
                result.backgroundError=phase->noise;
                const auto proposal=generic->fit(*phase,ignore,radius,*predict(time),trusted->second,time-trusted->first,check);
                if(proposal){result.strength=proposal->support;gate.candidateReason="generic-background";
                    historyCandidate=proposal->point;candidateFootprint=generic->entityFootprint(proposal->point,proposal->angle,size);
                    if(confirm(proposal->point,time,dt,"generic-background")){observed=proposal->point;observedAngle=proposal->angle;phaseObserved=true;result.confidence=std::min(.94,proposal->support);result.state="TRACKING";result.reason="Irregular contour observed against a recurring background";}}
                if(!observed){result.state="LOST";result.reason="Recurring background available; contour support is insufficient or unconfirmed";}
            }else if(!phase && !previous.empty() && !match.matched){
                const auto current=shortResidual(gray,transient,true);check();result.backgroundError=current.noise;
                observed=track(current.signal,longSignal,ignore,dt,time,result.confidence,result.strength,true,interfered,&historyCandidate);
                if(!interfered){result.state=observed?"TRACKING":"LOST";result.reason=observed?"Positive-motion observation of an irregular shape":"No confirmed irregular-shape observation";}
                if(observed){shapeMask=::cv::Mat::zeros(size,CV_8U);::cv::circle(shapeMask,rounded(*observed),int(radius*1.35),255,::cv::FILLED);}
            }else if(!interfered){
                clearCandidate();result.state="LOST";result.reason="No reliable background to confirm the contour";
            }
        }else if(interrupted && squarePhase && !whiteFound && (backgroundObserved || match.matched)){
            clearCandidate();result.state="LOST";result.reason="Waiting for an observed square contour";
        }else if(!previous.empty() && !(measured && interrupted && whiteFound)){
            check();const auto residual=shortResidual(gray,transient);check();shortSignal=residual.signal;result.backgroundError=residual.noise;
            auto alignIgnore=previousMask.clone();const auto prediction=predict(*previousTime);if(prediction)::cv::circle(alignIgnore,rounded(*prediction),int(radius*1.9),255,::cv::FILLED);
            const auto affine=align(previous,gray,alignIgnore,ignore);check();
            if(affine){pose+=Point(affine->at<float>(0,2),affine->at<float>(1,2));std::vector<const History*> refs;
                for(const auto& h:history)if(time-h.at>.9 && length(h.pose-pose)<18)refs.push_back(&h);
                std::sort(refs.begin(),refs.end(),[&](auto a,auto b){return length(a->pose-pose)<length(b->pose-pose);});double best=1e20;
                for(size_t i=0;i<std::min<size_t>(2,refs.size());++i){const auto& ref=*refs[i];const auto warp=align(ref.gray,gray,ref.mask,ignore);check();if(!warp)continue;const auto longResult=warpedResidual(ref.gray,gray,*warp,ref.mask,transient);
                    if(longResult.noise<std::max(8.,result.backgroundError*1.35) && longResult.noise<best){best=longResult.noise;longSignal=longResult.signal;longVisible=longResult.visible;}}
                if(!whiteFound && interfered && !dominantWhiteInterference && center)
                    track(shortSignal,longSignal,ignore,dt,time,result.confidence,result.strength,false,true);
                if(!whiteFound && !interfered && center){observed=track(shortSignal,longSignal,ignore,dt,time,result.confidence,result.strength);check();
                    if(observed){result.state="TRACKING";result.reason="Transparent-shape motion observation";shapeMask=::cv::Mat::zeros(size,CV_8U);::cv::circle(shapeMask,rounded(*observed),int(radius*1.35),255,::cv::FILLED);}
                    else {result.state=lastObserved && time-*lastObserved<.35?"PREDICTED":"LOST";result.confidence=result.state=="PREDICTED"?.2:0;}}
            }else if(!whiteFound && !interfered && model){clearCandidate();result.state="LOST";reason="Background registration failed";}
        }
        if(observed && !reachable(*observed,time)){observed.reset();shapeMask.release();}
        if(hardRejected || depleted){result.state="LOST";result.confidence=0;}
        std::optional<Point> recoveredVelocity;
        if(recovering){
            const auto evidence=whiteFound?Evidence::White:(circleFound || phaseObserved)?Evidence::Contour:Evidence::Motion;
            const double interval=recoveryTime?time-*recoveryTime:0;
            const double limit=std::min(std::max(radius*1.5,20.),radius*.6+size.width*.3*interval);
            // 恢复时运动峰必须靠近真实粒子。保留可能占用的历史遮罩，但不让远端尾部投票。
            if(observed && evidence==Evidence::Motion && (!gate.motionNearestParticleDistance
                    || *gate.motionNearestParticleDistance>detail::MotionSampleSupport::sigma)){
                observed.reset();
                gate.candidateReason="motion-recovery-unsupported";
                result.reason="Motion peak lacks close sample support for recovery";
            }
            const bool confirmed=observed && recoveryCandidate && interval>0 && interval<=.25
                && pendingEvidence==evidence && length(*observed-*recoveryCandidate)<=limit;
            if(confirmed){
                // 用中断后的两次观测重建速度，不对不可见的时间段做位置差分。
                const auto movement=(*observed-*recoveryCandidate)*float(1./std::max(.01,interval));
                recoveredVelocity=movement*std::min(1.f,float(size.width*.3)/std::max(length(movement),1.e-6f));
                recovering=false;recoveryTime.reset();recoveryCandidate.reset();
                result.reason="Consecutive observations confirmed recovery";
            }else{
                recoveryCandidate=observed;pendingEvidence=evidence;
                if(observed){recoveryTime=time;result.reason="Awaiting an independent recovery observation";}
                else recoveryTime.reset();
                result.state="RECOVERING";result.confidence=0;
            }
        }
        if(observed && !recovering && reachable(*observed,time)){
            if(match.observation)measuredTrack=true;
            if(recoveredVelocity)velocity=*recoveredVelocity;
            else if(center && lastObserved){const auto movement=(*observed-*center)*float(1./std::max(.01,time-*lastObserved));velocity=velocity*.65f+Point(std::clamp(movement.x,-250.f,250.f),std::clamp(movement.y,-250.f,250.f))*.35f;}
            const bool first=!model;center=observed;lastObserved=time;trusted=std::make_pair(time,*observed);trajectory.emplace_back(time,*observed);
            while(trajectory.size()>64 || (trajectory.size()>1 && time-trajectory.front().first>1))trajectory.pop_front();
            if(observedAngle)lastAngle=*observedAngle;
            if(whiteFound){particles.clear();weights.clear();if(!model)area=::cv::countNonZero(shapeMask);radius=std::max(12.,std::sqrt(area/std::numbers::pi));model=true;lastWhiteMask=shapeMask.clone();lastWhiteTime=time;missingSince.reset();misses=0;clearCandidate();
                const auto pattern=fittedWhite?whiteGeometry->model():whiteTemplate(shapeMask,*observed);lastAngle=fittedWhite?fittedWhite->angle:0;
                if(centerLock){
                    if(first && detail::CircleBackground::isDisk(shapeMask))circle=std::make_unique<detail::CircleBackground>();
                    else if(first && detail::CircleBackground::isSquare(shapeMask)){
                        circle=std::make_unique<detail::CircleBackground>(true);
                        squarePhase=std::make_unique<detail::ShapePhaseBackground>();
                        squarePhase->setTemplate(pattern);
                    }
                    else if(first)generic=std::make_unique<detail::ShapePhaseBackground>();
                    // Partial white fragments locate the target but cannot overwrite its complete template.
                    if(generic && !fittedWhite)generic->learnWhite(pattern,shapeMask,whiteIgnore);
                    if(circle){if(circle->square())backgroundSeed=BackgroundSeed{*center,velocity,time};circle->remember(gray,transient|ignore,shapeMask,time);}}
                if(!whiteGeometry)whiteGeometry=std::make_unique<detail::WhiteShape>(pattern);
                transparent=false;}
            else if(circleFound){
                // Different observation centers may be biased; a handoff must not interpret that as velocity.
                if(!backgroundObserved && backgroundSeed && !recoveredVelocity){const auto movement=(*observed-backgroundSeed->point)*float(1./std::max(.01,time-backgroundSeed->at));
                    velocity=backgroundSeed->velocity*.65f+Point(std::clamp(movement.x,-250.f,250.f),std::clamp(movement.y,-250.f,250.f))*.35f;}
                backgroundObserved=true;particles.clear();weights.clear();}
            else if(phaseObserved){particles.clear();weights.clear();}
        }
        ::cv::Mat bright;::cv::inRange(hsv,::cv::Scalar(0,0,220),::cv::Scalar(179,45,255),bright);::cv::Mat historyMask=transient|detail::dilate(bright,9);
        for(const auto location:{predict(time),recovering?observed:std::optional<Point>{}})if(location)::cv::circle(historyMask,rounded(*location),int(radius*1.65),255,::cv::FILLED);
        if(historyCandidate)detail::excludeHistoryCandidate(historyMask,*historyCandidate,radius,candidateFootprint);
        history.push_back({time,pose,gray.clone(),historyMask});while(history.size()>180 || (!history.empty() && time-history.front().at>12))history.pop_front();
        if(generic)generic->remember(gray,historyMask,time);
        if(measured && trusted){
            const double age=time-trusted->first;
            if(whiteFound || (age==0 && !recovering && (circleFound || phaseObserved))){
                measured->rememberMeasured(gray,historyMask|ignore,time);
            }else if(age>=0 && age<=.35){
                // 短暂漏测时只保留可信位置最大可能扫过范围以外的背景。
                ::cv::Mat blocked=historyMask|ignore;
                const double margin=radius*2.35+age*size.width*.3;
                ::cv::circle(blocked,rounded(trusted->second),int(std::ceil(margin)),255,::cv::FILLED);
                measured->rememberMeasured(gray,blocked,time);
            }
        }
        previous=gray;previousMask=transient;previousTime=time;
        // White coverage hides background; exclude fading edges from positive residual evidence.
        if(generic && whiteFound)previousMask=transient|detail::dilate(whiteFound->shape,9);
        // Between white-threshold loss and transparency confirmation, the entity may still occlude background.
        else if(generic && observed && !recovering && !transparent && result.state=="TRACKING")
            previousMask|=generic->entityFootprint(*observed,lastAngle,size);
        if(center && (result.state=="LOCKED" || result.state=="TRACKING" || result.state=="PREDICTED")){
            const auto p=result.state=="PREDICTED"?*predict(time):*center;result.point=Point(float(roi.x+p.x/scale),float(roi.y+p.y/scale));
            ::cv::Rect2f bounds;if(!shapeMask.empty() && ::cv::countNonZero(shapeMask))bounds=::cv::boundingRect(shapeMask);else bounds={p.x-float(radius*1.35),p.y-float(radius*1.35),float(radius*2.7),float(radius*2.7)};
            const int l=std::max(roi.x,int(std::nearbyint(roi.x+bounds.x/scale))),t=std::max(roi.y,int(std::nearbyint(roi.y+bounds.y/scale))),r=std::min(roi.br().x,int(std::nearbyint(roi.x+(bounds.x+bounds.width)/scale))),b=std::min(roi.br().y,int(std::nearbyint(roi.y+(bounds.y+bounds.height)/scale)));
            result.box=::cv::Rect(l,t,std::max(0,r-l),std::max(0,b-t));}
        if(!reason.empty())result.reason=reason;result.transparent=transparent;result.recovering=recovering;result.gate=gate;check();return result;
    }
};
Tracker::Tracker(::cv::Rect roi,bool locked):impl_(std::make_unique<Impl>(roi,locked)){}
Tracker::~Tracker()=default;
Tracker::Tracker(Tracker&&)noexcept=default;
Tracker& Tracker::operator=(Tracker&&)noexcept=default;
::cv::Size Tracker::processingSize()const noexcept{return impl_->size;}
void Tracker::reset(){impl_=std::make_unique<Impl>(impl_->roi,impl_->centerLock);}
TrackingResult Tracker::process(const ::cv::Mat& bgr,double time,const FrameMasks& masks,const std::function<void()>& check){return impl_->process(bgr,time,masks,check);}
} // namespace shapetrail
