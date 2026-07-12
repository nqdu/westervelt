#ifndef _WAVESEM_ACOUSTIC_SEISMOGRAM_INTERNAL_H
#define _WAVESEM_ACOUSTIC_SEISMOGRAM_INTERNAL_H

namespace WaveSem3D {
namespace acoustic {
namespace detail {

struct SeismoChunkInfo {
    int offset = -1;
    int nt_save = 0;
    bool first_chunk = false;
};

inline bool should_write_seismogram_chunk(int it, int nt, int nt_seismo)
{
    if(nt <= 0 || nt_seismo <= 0) {
        return false;
    }
    if(it < 0 || it >= nt) {
        return false;
    }

    return ((it + 1) % nt_seismo == 0) || (it == nt - 1);
}

inline SeismoChunkInfo get_seismogram_chunk_info(int it, int nt, int nt_seismo)
{
    SeismoChunkInfo info;
    if(!should_write_seismogram_chunk(it, nt, nt_seismo)) {
        return info;
    }

    info.offset = (it / nt_seismo) * nt_seismo;
    info.nt_save = (it + 1) - info.offset;
    info.first_chunk = (info.offset == 0);
    return info;
}

} // namespace detail
} // namespace acoustic
} // namespace WaveSem3D

#endif
