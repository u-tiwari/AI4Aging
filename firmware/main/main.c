#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "driver/gpio.h"
#include "driver/i2c.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// ================= I2C & TIMING CONFIGURATION =================
// Separate I2C buses keep MAX3010x pull-ups / LED pulses from disturbing MPU6050
#define MPU_SDA_PIN         21      // D21
#define MPU_SCL_PIN         22      // D22
#define MPU_I2C_PORT        I2C_NUM_0

#define MAX_SDA_PIN         19      // D19
#define MAX_SCL_PIN         18      // D18
#define MAX_I2C_PORT        I2C_NUM_1

#define MPU_I2C_FREQ_HZ     100000  // 100 kHz for MPU6050 (14-byte burst <1.6 ms)
#define MAX_I2C_FREQ_HZ     50000   // 50 kHz hardware I2C on MAX3010x (with external 1k pull-ups)
#define I2C_TIMEOUT_TICKS   pdMS_TO_TICKS(40)  // 4 ticks @ 100Hz RTOS (prevents 1-tick timeout)
#define SAMPLE_PERIOD_MS    20      // 50 Hz real-time loop
#define RECONNECT_TICKS     100     // Retry disconnected sensors every 2.0s
#define MAX_I2C_ERRORS      5       // Tolerate transient breadboard glitches before dropping sensor

#define MPU6050_ADDR        0x68
#define MAX3010X_ADDR       0x57

// ================= MPU6050 REGISTERS =================
#define MPU_PWR_MGMT_1      0x6B
#define MPU_PWR_MGMT_2      0x6C
#define MPU_SIGNAL_RESET    0x68
#define MPU_CONFIG          0x1A
#define MPU_GYRO_CONFIG     0x1B
#define MPU_ACCEL_CONFIG    0x1C
#define MPU_ACCEL_XOUT      0x3B
#define MPU_WHO_AM_I        0x75

// ================= MAX30102 / MAX30100 REGISTERS =================
#define MAX_PART_ID_REG     0xFF
#define MAX30100_PART_ID    0x11
#define MAX30102_PART_ID    0x15

// MAX30102 registers
#define MAX2_FIFO_WR_PTR    0x04
#define MAX2_OVF_COUNTER    0x05
#define MAX2_FIFO_RD_PTR    0x06
#define MAX2_FIFO_DATA      0x07
#define MAX2_FIFO_CONFIG    0x08
#define MAX2_MODE_CONFIG    0x09
#define MAX2_SPO2_CONFIG    0x0A
#define MAX2_LED1_PA        0x0C
#define MAX2_LED2_PA        0x0D

// MAX30100 registers
#define MAX0_FIFO_WR_PTR    0x02
#define MAX0_OVF_COUNTER    0x03
#define MAX0_FIFO_RD_PTR    0x04
#define MAX0_FIFO_DATA      0x05
#define MAX0_MODE_CONFIG    0x06
#define MAX0_SPO2_CONFIG    0x07
#define MAX0_LED_CONFIG     0x09

typedef enum {
    MAX_CHIP_NONE = 0,
    MAX_CHIP_30102,
    MAX_CHIP_30100,
} max_chip_t;

static const char *TAG = "AI4AGING_FW";
static uint8_t s_mpu_addr = MPU6050_ADDR;
static max_chip_t s_max_chip = MAX_CHIP_NONE;

static esp_err_t i2c_write_reg(i2c_port_t port, uint8_t address, uint8_t reg, uint8_t value)
{
    uint8_t data[2] = {reg, value};
    return i2c_master_write_to_device(port, address, data, sizeof(data), I2C_TIMEOUT_TICKS);
}

static esp_err_t i2c_read_reg(i2c_port_t port, uint8_t address, uint8_t reg, uint8_t *value)
{
    return i2c_master_write_read_device(port, address, &reg, 1, value, 1, I2C_TIMEOUT_TICKS);
}

static esp_err_t i2c_read_bytes(i2c_port_t port, uint8_t address, uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_master_write_read_device(port, address, &reg, 1, data, len, I2C_TIMEOUT_TICKS);
}

static esp_err_t max_write_reg(uint8_t reg, uint8_t value)
{
    return i2c_write_reg(MAX_I2C_PORT, MAX3010X_ADDR, reg, value);
}

static esp_err_t max_read_bytes(uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_read_bytes(MAX_I2C_PORT, MAX3010X_ADDR, reg, data, len);
}

static esp_err_t max_read_reg(uint8_t reg, uint8_t *value)
{
    return i2c_read_reg(MAX_I2C_PORT, MAX3010X_ADDR, reg, value);
}

static esp_err_t i2c_init_bus(i2c_port_t port, int sda_pin, int scl_pin, uint32_t clk_hz)
{
    // Send 9 SCL pulses to release any sensor stuck mid-byte after a reset/glitch
    gpio_set_direction(scl_pin, GPIO_MODE_OUTPUT_OD);
    gpio_set_direction(sda_pin, GPIO_MODE_INPUT_OUTPUT_OD);
    gpio_set_pull_mode(scl_pin, GPIO_PULLUP_ONLY);
    gpio_set_pull_mode(sda_pin, GPIO_PULLUP_ONLY);
    gpio_set_level(sda_pin, 1);
    for (int i = 0; i < 9; ++i) {
        gpio_set_level(scl_pin, 0);
        esp_rom_delay_us(15);
        gpio_set_level(scl_pin, 1);
        esp_rom_delay_us(15);
    }

    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = sda_pin,
        .scl_io_num = scl_pin,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = clk_hz,
    };

    esp_err_t err = i2c_param_config(port, &conf);
    if (err != ESP_OK) return err;
    err = i2c_driver_install(port, conf.mode, 0, 0, 0);
    if (err == ESP_OK) {
        i2c_set_timeout(port, 0xFFFFF);
    }
    return err;
}

static bool mpu6050_init(void)
{
    const uint8_t candidates[2] = {0x68, 0x69};
    uint8_t found_addr = 0;
    uint8_t who = 0;
    esp_err_t last_err = ESP_OK;
    for (int i = 0; i < 2; ++i) {
        last_err = i2c_read_reg(MPU_I2C_PORT, candidates[i], MPU_WHO_AM_I, &who);
        if (last_err == ESP_OK) {
            found_addr = candidates[i];
            break;
        }
    }
    if (found_addr == 0) {
        ESP_LOGW(TAG, "MPU probe failed: %s (D21_SDA=%d D22_SCL=%d)", esp_err_to_name(last_err), gpio_get_level(MPU_SDA_PIN), gpio_get_level(MPU_SCL_PIN));
        return false;
    }
    ESP_LOGW(TAG, "MPU detected addr=0x%02X WHO_AM_I=0x%02X", found_addr, who);
    s_mpu_addr = found_addr;

    // Full hardware reset + signal path reset (fixes stuck registers on some MPU6050/clone ICs)
    if (i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_PWR_MGMT_1, 0x80) != ESP_OK) return false;
    vTaskDelay(pdMS_TO_TICKS(100));
    i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_SIGNAL_RESET, 0x07);
    vTaskDelay(pdMS_TO_TICKS(50));

    // Wake up with internal 8MHz oscillator and ensure all 6 axes are enabled
    if (i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_PWR_MGMT_1, 0x00) != ESP_OK) return false;
    i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_PWR_MGMT_2, 0x00);
    vTaskDelay(pdMS_TO_TICKS(50));

    // DLPF = 3 (~44 Hz), +/- 250 deg/s gyro, +/- 2g accel
    i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_CONFIG, 0x03);
    i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_GYRO_CONFIG, 0x00);
    i2c_write_reg(MPU_I2C_PORT, s_mpu_addr, MPU_ACCEL_CONFIG, 0x00);
    return true;
}

static esp_err_t mpu6050_read_data(
    float *ax, float *ay, float *az,
    float *gx, float *gy, float *gz,
    float *temperature
)
{
    uint8_t data[14];
    esp_err_t err = i2c_read_bytes(MPU_I2C_PORT, s_mpu_addr, MPU_ACCEL_XOUT, data, sizeof(data));
    if (err != ESP_OK) return err;

    int16_t accel_x = (int16_t)((data[0] << 8) | data[1]);
    int16_t accel_y = (int16_t)((data[2] << 8) | data[3]);
    int16_t accel_z = (int16_t)((data[4] << 8) | data[5]);
    int16_t temp_raw = (int16_t)((data[6] << 8) | data[7]);
    int16_t gyro_x = (int16_t)((data[8] << 8) | data[9]);
    int16_t gyro_y = (int16_t)((data[10] << 8) | data[11]);
    int16_t gyro_z = (int16_t)((data[12] << 8) | data[13]);

    *ax = accel_x / 16384.0f;  // g
    *ay = accel_y / 16384.0f;
    *az = accel_z / 16384.0f;
    *gx = gyro_x / 131.0f;     // deg/s
    *gy = gyro_y / 131.0f;
    *gz = gyro_z / 131.0f;
    *temperature = (temp_raw / 340.0f) + 36.53f;
    return ESP_OK;
}

static bool max3010x_init(void)
{
    uint8_t part_id = 0;
    esp_err_t id_err = max_read_reg(MAX_PART_ID_REG, &part_id);
    if (id_err != ESP_OK) {
        ESP_LOGW(TAG, "MAX probe failed: %s (SDA=%d SCL=%d)", esp_err_to_name(id_err), gpio_get_level(MAX_SDA_PIN), gpio_get_level(MAX_SCL_PIN));
        s_max_chip = MAX_CHIP_NONE;
        return false;
    }
    if (part_id == 0x00 || part_id == 0xFF) {
        ESP_LOGW(TAG, "MAX invalid PART_ID=0x%02X", part_id);
        s_max_chip = MAX_CHIP_NONE;
        return false;
    }
    ESP_LOGW(TAG, "MAX detected PART_ID=0x%02X", part_id);

    if (part_id == MAX30100_PART_ID) {
        s_max_chip = MAX_CHIP_30100;
        if (max_write_reg(MAX0_MODE_CONFIG, 0x40) != ESP_OK) return false;
        vTaskDelay(pdMS_TO_TICKS(50));

        // SpO2 mode (Red + IR)
        if (max_write_reg(MAX0_MODE_CONFIG, 0x03) != ESP_OK) return false;
        // HI_RES_EN=1, 100 Hz sample rate, 1600 us pulse width (16-bit)
        if (max_write_reg(MAX0_SPO2_CONFIG, 0x47) != ESP_OK) return false;
        // Red ~11.0 mA (0x3), IR ~11.0 mA (0x3)
        if (max_write_reg(MAX0_LED_CONFIG, 0x33) != ESP_OK) return false;

        max_write_reg(MAX0_FIFO_WR_PTR, 0x00);
        max_write_reg(MAX0_OVF_COUNTER, 0x00);
        max_write_reg(MAX0_FIFO_RD_PTR, 0x00);
        return true;
    }

    // Default to MAX30102 (PART_ID == 0x15 or compatible clone)
    s_max_chip = MAX_CHIP_30102;
    if (max_write_reg(MAX2_MODE_CONFIG, 0x40) != ESP_OK) return false;
    vTaskDelay(pdMS_TO_TICKS(50));

    // Sample averaging = 4, FIFO rollover = enabled (25 Hz effective output at 100 Hz ADC)
    if (max_write_reg(MAX2_FIFO_CONFIG, 0x4F) != ESP_OK) return false;
    // Mode = Red + IR (SpO2 mode)
    if (max_write_reg(MAX2_MODE_CONFIG, 0x03) != ESP_OK) return false;
    // ADC range = 4096 nA, 100 Hz sample rate, 411 us pulse width (18-bit)
    if (max_write_reg(MAX2_SPO2_CONFIG, 0x27) != ESP_OK) return false;
    // LED currents (~7.2 mA; strong enough for clean PPG without saturation)
    if (max_write_reg(MAX2_LED1_PA, 0x24) != ESP_OK) return false;
    if (max_write_reg(MAX2_LED2_PA, 0x24) != ESP_OK) return false;

    max_write_reg(MAX2_FIFO_WR_PTR, 0x00);
    max_write_reg(MAX2_OVF_COUNTER, 0x00);
    max_write_reg(MAX2_FIFO_RD_PTR, 0x00);
    return true;
}

static esp_err_t max3010x_read_latest(uint32_t *red, uint32_t *ir)
{
    uint8_t write_ptr = 0;
    uint8_t read_ptr = 0;

    if (s_max_chip == MAX_CHIP_30100) {
        esp_err_t e1 = max_read_reg(MAX0_FIFO_WR_PTR, &write_ptr);
        if (e1 != ESP_OK) { ESP_LOGW(TAG, "MAX30100 WR_PTR err: %s", esp_err_to_name(e1)); return ESP_FAIL; }
        esp_err_t e2 = max_read_reg(MAX0_FIFO_RD_PTR, &read_ptr);
        if (e2 != ESP_OK) { ESP_LOGW(TAG, "MAX30100 RD_PTR err: %s", esp_err_to_name(e2)); return ESP_FAIL; }

        write_ptr &= 0x0F;
        read_ptr &= 0x0F;
        uint8_t num_samples = (write_ptr - read_ptr) & 0x0F;
        if (num_samples == 0) return ESP_ERR_NOT_FOUND;

        uint8_t fifo_data[4];
        uint8_t to_read = num_samples > 8 ? 8 : num_samples;
        for (uint8_t i = 0; i < to_read; ++i) {
            esp_err_t e3 = max_read_bytes(MAX0_FIFO_DATA, fifo_data, sizeof(fifo_data));
            if (e3 != ESP_OK) {
                ESP_LOGW(TAG, "MAX30100 FIFO err: %s", esp_err_to_name(e3));
                return ESP_FAIL;
            }
        }
        // MAX30100 FIFO order: IR (16-bit) then RED (16-bit); scale <<2 to match 18-bit backend thresholds
        uint32_t ir16 = ((uint32_t)fifo_data[0] << 8) | fifo_data[1];
        uint32_t red16 = ((uint32_t)fifo_data[2] << 8) | fifo_data[3];
        *ir = ir16 << 2;
        *red = red16 << 2;
        return ESP_OK;
    }

    esp_err_t e1 = max_read_reg(MAX2_FIFO_WR_PTR, &write_ptr);
    if (e1 != ESP_OK) { ESP_LOGW(TAG, "MAX30102 WR_PTR err: %s", esp_err_to_name(e1)); return ESP_FAIL; }
    esp_err_t e2 = max_read_reg(MAX2_FIFO_RD_PTR, &read_ptr);
    if (e2 != ESP_OK) { ESP_LOGW(TAG, "MAX30102 RD_PTR err: %s", esp_err_to_name(e2)); return ESP_FAIL; }

    write_ptr &= 0x1F;
    read_ptr &= 0x1F;
    uint8_t num_samples = (write_ptr - read_ptr) & 0x1F;
    if (num_samples == 0) {
        return ESP_ERR_NOT_FOUND;
    }

    uint8_t fifo_data[6];
    uint8_t to_read = num_samples > 8 ? 8 : num_samples;
    for (uint8_t i = 0; i < to_read; ++i) {
        if (max_read_bytes(MAX2_FIFO_DATA, fifo_data, sizeof(fifo_data)) != ESP_OK) {
            return ESP_FAIL;
        }
    }

    *red = (((uint32_t)fifo_data[0] << 16) | ((uint32_t)fifo_data[1] << 8) | fifo_data[2]) & 0x3FFFF;
    *ir = (((uint32_t)fifo_data[3] << 16) | ((uint32_t)fifo_data[4] << 8) | fifo_data[5]) & 0x3FFFF;
    return ESP_OK;
}

void app_main(void)
{
    // Suppress noisy INFO logs on UART0 so JSON lines stay clean
    esp_log_level_set("*", ESP_LOG_WARN);

    if (i2c_init_bus(MPU_I2C_PORT, MPU_SDA_PIN, MPU_SCL_PIN, MPU_I2C_FREQ_HZ) != ESP_OK) {
        ESP_LOGE(TAG, "MPU I2C init failed");
    }
    if (i2c_init_bus(MAX_I2C_PORT, MAX_SDA_PIN, MAX_SCL_PIN, MAX_I2C_FREQ_HZ) != ESP_OK) {
        ESP_LOGE(TAG, "MAX I2C init failed");
    }

    // One-time scan on MAX bus (both normal 19/18 and swapped 18/19) to see any responding I2C address
    for (int pass = 0; pass < 2; ++pass) {
        const char *lbl = (pass == 0) ? "BUS1(19/18)" : "BUS1_SWAP(18/19)";
        if (pass == 1) {
            i2c_driver_delete(MAX_I2C_PORT);
            i2c_init_bus(MAX_I2C_PORT, MAX_SCL_PIN, MAX_SDA_PIN, MAX_I2C_FREQ_HZ);
        }
        int found = 0;
        for (uint8_t addr = 0x08; addr <= 0x77; ++addr) {
            i2c_cmd_handle_t cmd = i2c_cmd_link_create();
            i2c_master_start(cmd);
            i2c_master_write_byte(cmd, (addr << 1) | I2C_MASTER_WRITE, true);
            i2c_master_stop(cmd);
            esp_err_t res = i2c_master_cmd_begin(MAX_I2C_PORT, cmd, pdMS_TO_TICKS(30));
            i2c_cmd_link_delete(cmd);
            if (res == ESP_OK) {
                ESP_LOGW(TAG, "%s found device at 0x%02X", lbl, addr);
                found++;
            }
        }
        if (found == 0) {
            ESP_LOGW(TAG, "%s scan: 0 devices found", lbl);
        }
    }
    i2c_driver_delete(MAX_I2C_PORT);
    i2c_init_bus(MAX_I2C_PORT, MAX_SDA_PIN, MAX_SCL_PIN, MAX_I2C_FREQ_HZ);

    bool mpu_ok = mpu6050_init();
    bool max_ok = max3010x_init();

    uint32_t last_red = 0;
    uint32_t last_ir = 0;
    uint32_t tick_count = 0;
    int mpu_err_count = 0;
    int max_err_count = 0;
    int max_empty_ticks = 0;
    TickType_t last_wake = xTaskGetTickCount();

    while (1) {
        tick_count++;

        // Periodically try to re-initialize disconnected sensors every 2 seconds
        if (!mpu_ok && (tick_count % RECONNECT_TICKS == 0)) {
            mpu_ok = mpu6050_init();
            if (mpu_ok) mpu_err_count = 0;
        }
        if (!max_ok && (tick_count % RECONNECT_TICKS == 0)) {
            max_ok = max3010x_init();
            if (max_ok) {
                max_err_count = 0;
                max_empty_ticks = 0;
            }
        }

        float ax = 0.0f, ay = 0.0f, az = 1.0f;
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        float temp = 0.0f;
        if (mpu_ok) {
            if (mpu6050_read_data(&ax, &ay, &az, &gx, &gy, &gz, &temp) == ESP_OK) {
                mpu_err_count = 0;
            } else if (++mpu_err_count >= MAX_I2C_ERRORS) {
                mpu_ok = false;
            }
        }

        int ppg_new = 0;
        if (max_ok) {
            esp_err_t max_res = max3010x_read_latest(&last_red, &last_ir);
            if (max_res == ESP_OK) {
                ppg_new = 1;
                max_err_count = 0;
                max_empty_ticks = 0;
            } else if (max_res == ESP_ERR_NOT_FOUND) {
                max_err_count = 0;
                // If FIFO stays empty >0.6s (e.g. sensor browned out into shutdown), re-initialize
                if (++max_empty_ticks >= 30) {
                    max_ok = false;
                    s_max_chip = MAX_CHIP_NONE;
                    last_red = 0;
                    last_ir = 0;
                }
            } else if (++max_err_count >= MAX_I2C_ERRORS) {
                max_ok = false;
                s_max_chip = MAX_CHIP_NONE;
                last_red = 0;
                last_ir = 0;
            }
        }

        int64_t ts_ms = esp_timer_get_time() / 1000LL;
        printf(
            "{\"t\":%lld,\"mpu\":%d,\"max\":%d,\"ppg\":%d,"
            "\"ax\":%.3f,\"ay\":%.3f,\"az\":%.3f,"
            "\"gx\":%.2f,\"gy\":%.2f,\"gz\":%.2f,"
            "\"temp\":%.1f,\"red\":%lu,\"ir\":%lu}\n",
            (long long)ts_ms,
            mpu_ok ? 1 : 0,
            max_ok ? 1 : 0,
            ppg_new,
            ax, ay, az,
            gx, gy, gz,
            temp,
            (unsigned long)last_red,
            (unsigned long)last_ir
        );
        fflush(stdout);

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
    }
}
