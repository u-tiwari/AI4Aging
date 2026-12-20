#include <stdio.h>
#include <stdint.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "driver/i2c.h"
#include "esp_err.h"
#include "esp_log.h"

// ================= I2C CONFIGURATION =================

#define SDA_PIN         21
#define SCL_PIN         22
#define I2C_PORT        I2C_NUM_0
#define I2C_FREQ        100000

#define MPU6050_ADDR    0x68
#define MAX30102_ADDR   0x57

static const char *TAG = "AI4AGING";

// ================= MPU6050 REGISTERS =================

#define MPU_PWR_MGMT_1  0x6B
#define MPU_ACCEL_XOUT  0x3B

// ================= MAX30102 REGISTERS =================

#define MAX_FIFO_WR_PTR 0x04
#define MAX_FIFO_RD_PTR 0x06
#define MAX_FIFO_DATA   0x07
#define MAX_FIFO_CONFIG 0x08
#define MAX_MODE_CONFIG 0x09
#define MAX_SPO2_CONFIG 0x0A
#define MAX_LED1_PA     0x0C
#define MAX_LED2_PA     0x0D

// ====================================================
// I2C WRITE
// ====================================================

static esp_err_t i2c_write_reg(uint8_t address,
                               uint8_t reg,
                               uint8_t value)
{
    uint8_t data[2] = {reg, value};

    return i2c_master_write_to_device(
        I2C_PORT,
        address,
        data,
        sizeof(data),
        pdMS_TO_TICKS(100)
    );
}

// ====================================================
// I2C READ REGISTER
// ====================================================

static esp_err_t i2c_read_reg(uint8_t address,
                              uint8_t reg,
                              uint8_t *value)
{
    return i2c_master_write_read_device(
        I2C_PORT,
        address,
        &reg,
        1,
        value,
        1,
        pdMS_TO_TICKS(100)
    );
}

// ====================================================
// I2C READ MULTIPLE BYTES
// ====================================================

static esp_err_t i2c_read_bytes(uint8_t address,
                                uint8_t reg,
                                uint8_t *data,
                                size_t len)
{
    return i2c_master_write_read_device(
        I2C_PORT,
        address,
        &reg,
        1,
        data,
        len,
        pdMS_TO_TICKS(100)
    );
}

// ====================================================
// I2C INITIALIZATION
// ====================================================

static void i2c_init(void)
{
    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = SDA_PIN,
        .scl_io_num = SCL_PIN,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = I2C_FREQ
    };

    ESP_ERROR_CHECK(i2c_param_config(I2C_PORT, &conf));

    ESP_ERROR_CHECK(
        i2c_driver_install(
            I2C_PORT,
            conf.mode,
            0,
            0,
            0
        )
    );
}

// ====================================================
// MPU6050 INITIALIZATION
// ====================================================

static void mpu6050_init(void)
{
    ESP_LOGI(TAG, "Initializing MPU6050...");

    // Wake up MPU6050
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MPU6050_ADDR,
            MPU_PWR_MGMT_1,
            0x00
        )
    );

    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_LOGI(TAG, "MPU6050 initialized");
}

// ====================================================
// MPU6050 DATA READING
// ====================================================

static esp_err_t mpu6050_read_data(
    float *ax,
    float *ay,
    float *az,
    float *gx,
    float *gy,
    float *gz,
    float *temperature
)
{
    uint8_t data[14];

    esp_err_t result = i2c_read_bytes(
        MPU6050_ADDR,
        MPU_ACCEL_XOUT,
        data,
        14
    );

    if (result != ESP_OK)
    {
        return result;
    }

    int16_t accel_x = (int16_t)((data[0] << 8) | data[1]);
    int16_t accel_y = (int16_t)((data[2] << 8) | data[3]);
    int16_t accel_z = (int16_t)((data[4] << 8) | data[5]);

    int16_t temp_raw = (int16_t)((data[6] << 8) | data[7]);

    int16_t gyro_x = (int16_t)((data[8] << 8) | data[9]);
    int16_t gyro_y = (int16_t)((data[10] << 8) | data[11]);
    int16_t gyro_z = (int16_t)((data[12] << 8) | data[13]);

    // Accelerometer: +/- 2g scale
    *ax = accel_x / 16384.0f;
    *ay = accel_y / 16384.0f;
    *az = accel_z / 16384.0f;

    // Gyroscope: +/- 250 degrees/sec
    *gx = gyro_x / 131.0f;
    *gy = gyro_y / 131.0f;
    *gz = gyro_z / 131.0f;

    // Temperature calculation
    *temperature = (temp_raw / 340.0f) + 36.53f;

    return ESP_OK;
}

// ====================================================
// MAX30102 INITIALIZATION
// ====================================================

static void max30102_init(void)
{
    ESP_LOGI(TAG, "Initializing MAX30102...");

    // Reset sensor
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_MODE_CONFIG,
            0x40
        )
    );

    vTaskDelay(pdMS_TO_TICKS(100));

    // FIFO configuration
    // Sample averaging: 4 samples
    // FIFO rollover enabled
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_FIFO_CONFIG,
            0x4F
        )
    );

    // Mode: Red + IR
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_MODE_CONFIG,
            0x03
        )
    );

    // SpO2 configuration
    // ADC range: 4096
    // Sample rate: 100 Hz
    // Pulse width: 411 us / 18-bit
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_SPO2_CONFIG,
            0x27
        )
    );

    // Red LED current
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_LED1_PA,
            0x24
        )
    );

    // IR LED current
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            MAX_LED2_PA,
            0x24
        )
    );

    // Clear FIFO pointers
    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            0x04,
            0x00
        )
    );

    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            0x05,
            0x00
        )
    );

    ESP_ERROR_CHECK(
        i2c_write_reg(
            MAX30102_ADDR,
            0x06,
            0x00
        )
    );

    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_LOGI(TAG, "MAX30102 initialized");
}

// ====================================================
// MAX30102 FIFO READING
// ====================================================

static esp_err_t max30102_read_sample(
    uint32_t *red,
    uint32_t *ir
)
{
    uint8_t write_ptr;
    uint8_t read_ptr;

    // Read FIFO write pointer
    if (i2c_read_reg(
            MAX30102_ADDR,
            MAX_FIFO_WR_PTR,
            &write_ptr) != ESP_OK)
    {
        return ESP_FAIL;
    }

    // Read FIFO read pointer
    if (i2c_read_reg(
            MAX30102_ADDR,
            MAX_FIFO_RD_PTR,
            &read_ptr) != ESP_OK)
    {
        return ESP_FAIL;
    }

    // FIFO pointers are 5-bit values
    write_ptr &= 0x1F;
    read_ptr &= 0x1F;

    // Check if new sample exists
    if (write_ptr == read_ptr)
    {
        return ESP_ERR_NOT_FOUND;
    }

    uint8_t fifo_data[6];

    // Read one Red + IR sample
    if (i2c_read_bytes(
            MAX30102_ADDR,
            MAX_FIFO_DATA,
            fifo_data,
            6) != ESP_OK)
    {
        return ESP_FAIL;
    }

    // Extract Red sample
    *red = ((uint32_t)fifo_data[0] << 16) |
           ((uint32_t)fifo_data[1] << 8) |
           fifo_data[2];

    // Extract IR sample
    *ir = ((uint32_t)fifo_data[3] << 16) |
          ((uint32_t)fifo_data[4] << 8) |
          fifo_data[5];

    // MAX30102 uses 18-bit values
    *red &= 0x3FFFF;
    *ir &= 0x3FFFF;

    return ESP_OK;
}

// ====================================================
// APPLICATION
// ====================================================

void app_main(void)
{
    i2c_init();

    // Initialize both sensors
    mpu6050_init();
    max30102_init();

    printf("\n");
    printf("========================================\n");
    printf("       AI4AGING SENSOR MONITOR\n");
    printf("========================================\n");
    printf("MPU6050   : ACTIVE\n");
    printf("MAX30102   : ACTIVE\n");
    printf("========================================\n\n");

    while (1)
    {
        // MPU6050 variables
        float ax, ay, az;
        float gx, gy, gz;
        float temperature;

        // MAX30102 variables
        uint32_t red = 0;
        uint32_t ir = 0;

        // Read MPU6050
        esp_err_t mpu_result = mpu6050_read_data(
            &ax,
            &ay,
            &az,
            &gx,
            &gy,
            &gz,
            &temperature
        );

        // Read MAX30102
        esp_err_t max_result = max30102_read_sample(
            &red,
            &ir
        );

        printf("\n----------------------------------------\n");

        // MPU6050 output
        if (mpu_result == ESP_OK)
        {
            float magnitude = sqrtf(
                (ax * ax) +
                (ay * ay) +
                (az * az)
            );

            printf("MPU6050 ACCEL (g)\n");
            printf("X: %.2f | Y: %.2f | Z: %.2f\n",
                   ax, ay, az);

            printf("Acceleration Magnitude: %.2f g\n",
                   magnitude);

            printf("\nMPU6050 GYRO (deg/s)\n");
            printf("X: %.2f | Y: %.2f | Z: %.2f\n",
                   gx, gy, gz);

            printf("\nTemperature: %.2f C\n",
                   temperature);
        }
        else
        {
            printf("MPU6050 read error\n");
        }

        // MAX30102 output
        if (max_result == ESP_OK)
        {
            printf("\nMAX30102\n");
            printf("RED: %lu | IR: %lu\n",
                   (unsigned long)red,
                   (unsigned long)ir);
        }
        else if (max_result == ESP_ERR_NOT_FOUND)
        {
            printf("\nMAX30102: Waiting for new sample...\n");
        }
        else
        {
            printf("\nMAX30102 read error\n");
        }

        printf("----------------------------------------\n");

        vTaskDelay(pdMS_TO_TICKS(100));
    }
}