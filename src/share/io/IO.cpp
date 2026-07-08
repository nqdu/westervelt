#include <string>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>

namespace WaveSem3D {

namespace IO {


/**
 * @brief create a directory if it does not exist
 * @param dirname directory name
 */
void sys_mkdir(const std::string &dirname)
{
    if(opendir(dirname.data()) == NULL){
        mkdir(dirname.data(),0777);
    } 
}

/**
 * @brief check if file exist 
 * 
 * @param filename filename
 * @return true if exist
 * @return false 
 */
bool sys_inquire(const std::string &filename)
{
    return access(filename.c_str(),F_OK) == 0;
}

}   // namespace IO

}   // namespace WaveSem3D