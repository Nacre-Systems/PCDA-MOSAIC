// Test the swept volume from an endpoint pose upward to infinite z.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void paths(int nf, const double* xyz, const double* box, int na,
                      const double* floors2, int ns, const double* targets,
                      const double* outward, int ng, const double* directions,
                      const double* offsets, int* valid, int* witness) {
    const int nx = static_cast<int>(box[0] / 0.5), ny = static_cast<int>(box[1] / 0.5);
    std::vector<std::vector<int>> bins(nx * ny);
    const auto bin = [](double v, double length, int n) {
        const double t = v/length - std::floor(v/length);
        return std::min(n-1, static_cast<int>(t*n));
    };
    for (int f=0; f<nf; ++f)
        bins[bin(xyz[3*f],box[0],nx)*ny+bin(xyz[3*f+1],box[1],ny)].push_back(f);
    for (int s=0; s<ns; ++s) {
        valid[s]=0; witness[s]=-1;
        for (int g=0; g<ng; ++g) {
            double radial = 0;
            for (int k=0;k<3;++k) radial+=outward[3*s+k]*directions[3*g+k];
            if(radial<=0) continue;
            bool clear=true;
            for (int a=0; a<na && clear; ++a) {
                const double* off=offsets+(g*na+a)*3;
                const double x=targets[3*s]+off[0], y=targets[3*s+1]+off[1], z=targets[3*s+2]+off[2];
                const int ix=bin(x,box[0],nx), iy=bin(y,box[1],ny);
                for(int i=-1;i<=1 && clear;++i) for(int j=-1;j<=1 && clear;++j) {
                    const auto& ids=bins[((ix+i+nx)%nx)*ny+((iy+j+ny)%ny)];
                    for (int f:ids) {
                        double dx=x-xyz[f*3], dy=y-xyz[f*3+1], dz=std::max(0.,z-xyz[f*3+2]);
                        if(dz>=0.5) continue;
                        dx-=std::nearbyint(dx/box[0])*box[0]; dy-=std::nearbyint(dy/box[1])*box[1];
                        if(dx*dx+dy*dy+dz*dz<floors2[a*nf+f]) {clear=false;break;}
                    }
                }
            }
            if(clear){if(witness[s]<0)witness[s]=g; ++valid[s];}
        }
    }
}
