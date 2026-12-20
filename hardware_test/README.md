# Hardware Test — AI4Aging Sensor Monitor

ESP-IDF firmware for the **ESP32** that reads motion and optical sensor data over I2C from an **MPU6050** IMU and a **MAX30102** pulse oximeter / heart-rate sensor, and prints the readings over serial.

## Hardware

- ESP32 development board
- MPU6050 (6-axis accelerometer + gyroscope + temperature)
- MAX30102 (Red + IR optical sensor)

### Wiring (I2C)

Both sensors share the same I2C bus (`I2C_NUM_0`, 100 kHz, internal pull-ups enabled):

| ESP32 Pin | Sensor Pin |
| --- | --- |
| GPIO 21 | SDA |
| GPIO 22 | SCL |
| 3.3V | VCC / VIN |
| GND | GND |

| Sensor | I2C Address |
| --- | --- |
| MPU6050 | `0x68` |
| MAX30102 | `0x57` |

## Sensor Configuration

- **MPU6050**
  - Accelerometer range: ±2 g (`16384 LSB/g`), reports X/Y/Z and acceleration magnitude
  - Gyroscope range: ±250 °/s (`131 LSB/(°/s)`), reports X/Y/Z
  - Internal die temperature in °C
- **MAX30102**
  - Mode: Red + IR (`0x03`)
  - ADC range: 4096, sample rate: 100 Hz, pulse width: 411 µs (18-bit)
  - FIFO sample averaging: 4 samples, rollover enabled
  - Red / IR LED current register: `0x24`
- Polling interval: 100 ms

## Project Structure

```text
.
├── CMakeLists.txt
├── main/
│   ├── CMakeLists.txt
│   └── main.c
├── .gitignore
└── README.md
```

## Prerequisites

- [ESP-IDF v5.2.6](https://docs.espressif.com/projects/esp-idf/en/v5.2.6/esp32/get-started/) (or a compatible 5.x release with the legacy `driver/i2c.h` driver)

## Build & Flash

Open an ESP-IDF terminal in the project root and run:

```bash
idf.py set-target esp32
idf.py build
idf.py -p <PORT> flash monitor
```

Replace `<PORT>` with your serial port (for example, `COM3` on Windows or `/dev/ttyUSB0` on Linux). The serial monitor runs at `115200` baud.

Press `Ctrl+]` to exit the monitor.

## Sample Output

```text
========================================
       AI4AGING SENSOR MONITOR
========================================
MPU6050   : ACTIVE
MAX30102   : ACTIVE
========================================

----------------------------------------
MPU6050 ACCEL (g)
X: 0.01 | Y: -0.02 | Z: 1.00
Acceleration Magnitude: 1.00 g

MPU6050 GYRO (deg/s)
X: -0.15 | Y: 0.08 | Z: 0.02

Temperature: 26.45 C

MAX30102
RED: 54321 | IR: 67890
----------------------------------------
```

*(Numeric values shown above are illustrative.)*

## Troubleshooting

- **`ESP_ERR_NOT_FOUND` / `MAX30102: Waiting for new sample...`**: No unread sample was in the FIFO during that poll cycle; this is normal between samples.
- **I2C read errors or `ESP_ERROR_CHECK` reset on boot**: Verify SDA/SCL wiring, 3.3V power, and that the sensor breakout boards pull up correctly and respond at `0x68` and `0x57`.
- **No floating-point values or garbled output**: Confirm the serial monitor baud rate is `115200`.
