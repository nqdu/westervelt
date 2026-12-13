#include <gtest/gtest.h>

#include "share/io/hdf5io.hpp"

#include <mpi.h>
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using WaveSem3D::HDF5File;

int mpi_rank()
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
}

bool has_parallel_hdf5()
{
#ifdef H5_HAVE_PARALLEL
    return true;
#else
    return false;
#endif
}

class HDF5IOTest : public ::testing::Test {
protected:
    static std::string test_file_path(const char *suffix)
    {
        // unit_hdf5io_serial and unit_hdf5io_parallel run this same binary and
        // ctest -j may start them together: the rank count keeps their files
        // apart, or one loses the HDF5 file lock (errno 11) to the other
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string base = std::string("/tmp/wsem_hdf5io_np") + std::to_string(nprocs) + "_" +
                           info->test_suite_name() + "_" + info->name();
        std::replace(base.begin(), base.end(), '/', '_');
        return base + "_" + suffix + ".h5";
    }

    static void cleanup_file(const std::string &path)
    {
        const int rank = mpi_rank();
        if(rank == 0) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
};

TEST_F(HDF5IOTest, ConstructorOpenAndClose)
{
    const std::string path = test_file_path("ctor");
    cleanup_file(path);

    HDF5File file(path, "w");
    if(has_parallel_hdf5() || mpi_rank() == 0) {
        EXPECT_GE(file.file_id, 0);
    }
    else {
        EXPECT_EQ(file.file_id, H5I_INVALID_HID);
    }
    file.close();

    cleanup_file(path);
}

TEST_F(HDF5IOTest, CreateOrOpenDatasetWorks)
{
    const std::string path = test_file_path("create_or_open");
    cleanup_file(path);

    HDF5File file(path, "w");

    const int rank = mpi_rank();
    const hsize_t dims[2] = {2, 3};
    if(has_parallel_hdf5() || rank == 0) {
        hid_t dset1 = file.create_or_open_dataset("/d0", 2, H5T_NATIVE_INT32, dims);
        EXPECT_GE(dset1, 0);
        H5Dclose(dset1);

        hid_t dset2 = file.create_or_open_dataset("/d0", 2, H5T_NATIVE_INT32, dims);
        EXPECT_GE(dset2, 0);
        H5Dclose(dset2);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    std::vector<hsize_t> inq_dims;
    hid_t dset3 = file.inquire_var("/d0", inq_dims);
    if(has_parallel_hdf5() || rank == 0) {
        EXPECT_GE(dset3, 0);
    }
    else {
        EXPECT_EQ(dset3, H5I_INVALID_HID);
    }
    ASSERT_EQ(inq_dims.size(), 2u);
    EXPECT_EQ(inq_dims[0], 2u);
    EXPECT_EQ(inq_dims[1], 3u);
    if(dset3 >= 0) {
        H5Dclose(dset3);
    }

    file.close();
    cleanup_file(path);
}

TEST_F(HDF5IOTest, CreateDeleteGroupAndInquireGroup)
{
    const std::string path = test_file_path("group_ops");
    cleanup_file(path);

    HDF5File file(path, "w");

    file.create_group("/g1");
    int data[2] = {1, 2};
    file.put_var("/g1/dset", data, {2});

    std::vector<std::string> names;
    file.inquire_grp("/g1", names);
    ASSERT_EQ(names.size(), 1u);
    EXPECT_EQ(names[0], "dset");

    file.delete_group("/g1");
    names.clear();
    file.inquire_grp("/g1", names);
    EXPECT_TRUE(names.empty());

    file.close();
    cleanup_file(path);
}

TEST_F(HDF5IOTest, PutGetVarRoundTrip)
{
    const std::string path = test_file_path("var_roundtrip");
    cleanup_file(path);

    HDF5File file(path, "w");
    std::vector<double> in = {0.5, 1.5, 2.5, 3.5, 4.5, 5.5};
    file.put_var("/v", in.data(), {2, 3});
    file.close();

    HDF5File file_r(path, "r");
    std::vector<double> out(6, -1.0);
    file_r.get_var("/v", out.data(), {2, 3});
    file_r.close();

    EXPECT_EQ(in, out);
    cleanup_file(path);
}

TEST_F(HDF5IOTest, PutGetVarWithRankSelector)
{
    const std::string path = test_file_path("var_ranked");
    cleanup_file(path);

    HDF5File file(path, "w");
    std::vector<int32_t> in = {7, 8, 9, 10};
    file.put_var("/ranked", in.data(), {4}, 0);

    std::vector<int32_t> out(4, -1);
    file.get_var("/ranked", out.data(), {4}, 0);
    file.close();

    if(mpi_rank() == 0) {
        EXPECT_EQ(in, out);
    }
    else {
        EXPECT_EQ(out, std::vector<int32_t>(4, -1));
    }
    cleanup_file(path);
}

TEST_F(HDF5IOTest, NumericAttributesOnGroupAndDataset)
{
    const std::string path = test_file_path("attr_num");
    cleanup_file(path);

    HDF5File file(path, "w");
    file.create_group("/grp");

    int dset_data[3] = {11, 22, 33};
    file.put_var("/dset", dset_data, {3});

    std::array<double, 2> root_attr = {3.14, 2.71};
    file.put_attr("root_attr", root_attr.data(), root_attr.size(), "/");

    std::array<int, 3> dset_attr = {4, 5, 6};
    file.put_attr("dset_attr", dset_attr.data(), dset_attr.size(), "/dset");

    std::array<double, 2> root_out = {0.0, 0.0};
    file.get_attr("root_attr", root_out.data(), root_out.size(), "/");
    EXPECT_DOUBLE_EQ(root_out[0], root_attr[0]);
    EXPECT_DOUBLE_EQ(root_out[1], root_attr[1]);

    std::array<int, 3> dset_out = {0, 0, 0};
    file.get_attr("dset_attr", dset_out.data(), dset_out.size(), "/dset");
    EXPECT_EQ(dset_out, dset_attr);

    file.close();
    cleanup_file(path);
}

/// scalar-dataspace attribute on "/", as h5py writes f.attrs[name] = value
void write_scalar_attr(hid_t file_id, const char *name, hid_t type, const void *value)
{
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(file_id, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    ASSERT_GE(attr, 0);
    ASSERT_GE(H5Awrite(attr, type, value), 0);
    H5Aclose(attr);
    H5Sclose(space);
}

TEST_F(HDF5IOTest, NumericAttributesConvertToTheCallersType)
{
    const std::string path = test_file_path("attr_conv");
    cleanup_file(path);

    HDF5File file(path, "w");

    const int64_t i64[2] = {7, -3};
    const double f64[2] = {0.1, 2.5};
    const int i32[1] = {42};
    file.put_attr("i64", i64, 2, "/");
    file.put_attr("f64", f64, 2, "/");
    file.put_attr("i32", i32, 1, "/");

    // scalar int64 / float64 attributes, the way h5py stores Python ints and floats
    const int64_t nevts = 3;
    const double f0 = 1.5;
    if(has_parallel_hdf5() || mpi_rank() == 0) {   // serial HDF5: only rank 0 holds the file
        write_scalar_attr(file.file_id, "nevts", H5T_STD_I64LE, &nevts);
        write_scalar_attr(file.file_id, "f0", H5T_IEEE_F64LE, &f0);
    }

    // int64 into int: the neighbour of the target must stay untouched
    struct { int v[2]; int guard; } in32 = {{0, 0}, -99};
    file.get_attr("i64", in32.v, 2, "/");
    EXPECT_EQ(in32.v[0], 7);
    EXPECT_EQ(in32.v[1], -3);
    EXPECT_EQ(in32.guard, -99);

    float f32[2] = {0.f, 0.f};
    file.get_attr("f64", f32, 2, "/");
    EXPECT_EQ(f32[0], 0.1f);
    EXPECT_EQ(f32[1], 2.5f);

    double d = 0;
    file.get_attr("i32", &d, 1, "/");
    EXPECT_EQ(d, 42.0);

    struct { int v; int guard; } nev = {0, -99};
    file.get_attr("nevts", &nev.v, 1, "/");
    EXPECT_EQ(nev.v, 3);
    EXPECT_EQ(nev.guard, -99);

    double f0_out = 0;
    file.get_attr("f0", &f0_out, 1, "/");
    EXPECT_EQ(f0_out, 1.5);

    file.close();
    cleanup_file(path);
}

TEST_F(HDF5IOTest, StringAttributesOnGroupAndDataset)
{
    const std::string path = test_file_path("attr_str");
    cleanup_file(path);

    HDF5File file(path, "w");
    file.create_group("/grp");

    int dset_data[2] = {1, 2};
    file.put_var("/dset", dset_data, {2});

    const std::string group_info = "group-meta";
    const std::string dset_info = "dataset-meta";
    file.put_attr("group_info", group_info, "/grp");
    file.put_attr("dset_info", dset_info, "/dset");

    std::string group_out;
    std::string dset_out;
    file.get_attr("group_info", group_out, "/grp");
    file.get_attr("dset_info", dset_out, "/dset");

    EXPECT_EQ(group_out, group_info);
    EXPECT_EQ(dset_out, dset_info);

    file.close();
    cleanup_file(path);
}

} // namespace
