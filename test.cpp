#include "DataManager.hpp"

int main () {
    using namespace WaveSem3D;
    DataManager dm;
    auto view = dm.add<double>("test", 10,20,30);

    for(int i=0;i<10;i++)
        for(int j=0;j<20;j++)
            for(int k=0;k<30;k++)
                view(i,j,k) = i*100+j*10+k;

}