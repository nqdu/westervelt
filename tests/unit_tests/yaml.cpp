#include "gtest/gtest.h"
#include <fstream>
#include <string>
#include <cstdio>
#include <vector>
#include <string>
#include "yaml-cpp/yaml.h"


#define TEST_CONFIG_FILE "temp_test_config.yaml"

void parse_attenuation_data(const std::string& filename, 
                            std::vector<float>& wsls_out, 
                            bool& enabled_out) {
    try {
        YAML::Node config = YAML::LoadFile(filename);
        const auto &attenuation_node = config["materials"]["attenuation"];

        // Assignments are directly to the passed reference variables
        wsls_out = attenuation_node["wsls"].as<std::vector<float>>();
        enabled_out = attenuation_node["enabled"].as<bool>();
        
    } catch (const YAML::BadFile& e) {
        throw std::runtime_error("YAML parsing error: File not found or invalid: " + filename);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("YAML parsing error: Invalid format or missing key: " + std::string(e.what()));
    }
}

class AttenuationParserTest : public ::testing::Test {
protected:
    // Helper function to create the temporary test file
    void CreateTestFile(const std::string& content) {
        std::ofstream outfile(TEST_CONFIG_FILE);
        outfile << content;
        outfile.close();
    }

    // Runs after every test to clean up
    void TearDown() override {
        std::remove(TEST_CONFIG_FILE); 
    }
};

// --- Test Case 1: Happy Path ---
TEST_F(AttenuationParserTest, ParsesCorrectValues) {
    // 1. Arrange: Create the valid YAML content
    const std::string yaml_content = R"V0G0N(
materials:
    attenuation:
        enabled: true
        wsls: [1.0, 2.5, 3.0]
)V0G0N";
    CreateTestFile(yaml_content);

    // Initialize the variables that the function will populate
    std::vector<float> wsls_result;
    bool enabled_result = false;

    // 2. Act: Call the function under test, passing the variables by reference
    parse_attenuation_data(TEST_CONFIG_FILE, wsls_result, enabled_result);

    // 3. Assert: Check the resulting values
    ASSERT_TRUE(enabled_result);
    ASSERT_EQ(wsls_result.size(), 3);
    
    // Check vector values
    ASSERT_NEAR(wsls_result[0], 1.0f, 1e-6);
    ASSERT_NEAR(wsls_result[1], 2.5f, 1e-6);
    ASSERT_NEAR(wsls_result[2], 3.0f, 1e-6);
}

// --- Test Case 2: Error Handling (Missing Key) ---
TEST_F(AttenuationParserTest, ThrowsIfWslsKeyIsMissing) {
    const std::string yaml_content = R"V0G0N(
materials:
    attenuation:
        enabled: true
)V0G0N";
    CreateTestFile(yaml_content);

    std::vector<float> wsls_result;
    bool enabled_result = false;
    
    // 2. Assert: Check that the function throws a runtime error
    ASSERT_THROW({
        parse_attenuation_data(TEST_CONFIG_FILE, wsls_result, enabled_result);
    }, std::runtime_error);
}