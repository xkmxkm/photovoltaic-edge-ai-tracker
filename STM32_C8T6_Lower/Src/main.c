/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : STM32F103C8T6 camera-guided solar tracker lower controller.
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "i2c.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
typedef enum {
  TRACK_MODE_CAM = 0,
  TRACK_MODE_MANUAL = 1,
  TRACK_MODE_PARK = 2
} TrackMode;

typedef struct {
  uint16_t bus_mv;
  int16_t current_ma;
  int32_t power_mw;
  uint8_t ok;
} PvPowerSample;

typedef struct {
  PvPowerSample pv_power;
} SensorState;

typedef struct {
  int pan_angle;
  int tilt_angle;
  TrackMode mode;
  int last_dx;
  int last_dy;
  uint32_t flags;
  uint32_t last_cmd_ms;
} ControlState;
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define UART_RX_LINE_MAX 96
#define STATUS_PERIOD_MS 1000U
#define SENSOR_PERIOD_MS 1000U
#define LINK_TIMEOUT_MS 5000U

#define SERVO_MIN_ANGLE 0
#define SERVO_MAX_ANGLE 180
#define SERVO_CENTER_ANGLE 90
#define SERVO_PAN_MIN_ANGLE 15
#define SERVO_PAN_MAX_ANGLE 165
#define SERVO_TILT_MIN_ANGLE 25
#define SERVO_TILT_MAX_ANGLE 155
#define SERVO_MIN_US 500
#define SERVO_MAX_US 2500
#define SERVO_STEP_MAX_DELTA 30

/* Camera offset convention: dx > 0 means light is right of image center;
 * dy > 0 means light is below image center. Reverse signs here after real test.
 */
#define CAM_DEADBAND_PX 20
#define CAM_PIXELS_PER_STEP 80
#define CAM_MAX_STEP_DEG 5
#define PAN_REVERSE 0
#define TILT_REVERSE 0

#define INA226_I2C_ADDR_DEFAULT 0x40
#define INA226_I2C_ADDR_MIN 0x40
#define INA226_I2C_ADDR_MAX 0x4F
#define INA226_SHUNT_OHMS 0.1f

#define OLED_I2C_ADDR_DEFAULT 0x3C
#define OLED_I2C_ADDR_ALT 0x3D
#define OLED_WIDTH 128U
#define OLED_HEIGHT 64U
#define OLED_PAGES (OLED_HEIGHT / 8U)
#define OLED_BUFFER_SIZE (OLED_WIDTH * OLED_PAGES)
#define OLED_COLUMN_OFFSET 2U

#define LED_PORT GPIOC
#define LED_PIN GPIO_PIN_13

#define FAULT_NONE 0x0000U
#define FAULT_LINK_LOST 0x0001U
#define FAULT_INA226 0x0002U
#define FAULT_OLED 0x0004U
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
static uint8_t uart_rx_byte;
static char uart_line[UART_RX_LINE_MAX];
static volatile uint16_t uart_line_len = 0;
static volatile uint8_t uart_line_ready = 0;

static SensorState g_sensor;
static ControlState g_control = {
    .pan_angle = SERVO_CENTER_ANGLE,
    .tilt_angle = SERVO_CENTER_ANGLE,
    .mode = TRACK_MODE_CAM,
    .last_dx = 0,
    .last_dy = 0,
    .flags = FAULT_NONE,
    .last_cmd_ms = 0,
};
static uint8_t g_ina226_addr7 = INA226_I2C_ADDR_DEFAULT;
static uint16_t g_ina226_scan_mask = 0;
static uint8_t g_oled_addr7 = OLED_I2C_ADDR_DEFAULT;
static uint8_t g_oled_ok = 0;
static uint8_t g_oled_buffer[OLED_BUFFER_SIZE];
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void UART_Printf(const char *fmt, ...);
static void UART_ProcessLine(char *line);
static uint8_t UART_NormalizeLine(char *line);
static uint8_t UART_ParseInt(const char *text, int *value);
static uint8_t UART_ParseIntPair(const char *text, int *first, int *second);
static void Control_ApplyCameraOffset(int dx, int dy);
static void Control_SetServo(int pan_angle, int tilt_angle);
static void Control_Park(void);
static void Control_MarkCommandSeen(void);
static void Control_FailsafeCheck(void);
static void Sensors_Update(void);
static void Status_Send(void);
static HAL_StatusTypeDef INA226_WriteReg(uint8_t reg, uint16_t value);
static HAL_StatusTypeDef INA226_ReadReg(uint8_t reg, uint16_t *value);
static uint8_t INA226_ProbeAddress(uint8_t addr7);
static uint8_t INA226_ScanAndInit(void);
static uint8_t INA226_Init(void);
static PvPowerSample INA226_ReadPvPower(void);
static HAL_StatusTypeDef OLED_WriteCommand(uint8_t cmd);
static HAL_StatusTypeDef OLED_WriteData(const uint8_t *data, uint16_t len);
static uint8_t OLED_ScanAndInit(void);
static void OLED_ClearBuffer(void);
static void OLED_FillBuffer(uint8_t pattern);
static void OLED_DrawString(uint8_t x, uint8_t page, const char *text);
static void OLED_DrawGlyph16(uint8_t x, uint8_t page, const uint8_t glyph[32]);
static void OLED_DrawChinese2(uint8_t x, uint8_t page, const uint8_t left[32], const uint8_t right[32]);
static void OLED_Refresh(void);
static void OLED_UpdateStatus(void);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
static int ClampInt(int value, int min_value, int max_value)
{
  if (value < min_value) {
    return min_value;
  }
  if (value > max_value) {
    return max_value;
  }
  return value;
}

static int AbsInt(int value)
{
  return value < 0 ? -value : value;
}

static uint32_t AbsLong(int32_t value)
{
  return (value < 0) ? (uint32_t)(-value) : (uint32_t)value;
}

static uint16_t Servo_AngleToPulseUs(int angle)
{
  angle = ClampInt(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
  return (uint16_t)(SERVO_MIN_US + ((SERVO_MAX_US - SERVO_MIN_US) * angle) / 180);
}

static void OLED_GetGlyph5x7(char c, uint8_t glyph[5])
{
  memset(glyph, 0, 5);

  if (c >= 'a' && c <= 'z') {
    c = (char)(c - 'a' + 'A');
  }

  switch (c) {
    case ' ':
      break;
    case '+':
      glyph[0] = 0x08; glyph[1] = 0x08; glyph[2] = 0x3E; glyph[3] = 0x08; glyph[4] = 0x08;
      break;
    case '-':
      glyph[0] = 0x08; glyph[1] = 0x08; glyph[2] = 0x08; glyph[3] = 0x08; glyph[4] = 0x08;
      break;
    case '.':
      glyph[0] = 0x00; glyph[1] = 0x60; glyph[2] = 0x60; glyph[3] = 0x00; glyph[4] = 0x00;
      break;
    case '/':
      glyph[0] = 0x20; glyph[1] = 0x10; glyph[2] = 0x08; glyph[3] = 0x04; glyph[4] = 0x02;
      break;
    case ':':
      glyph[0] = 0x00; glyph[1] = 0x36; glyph[2] = 0x36; glyph[3] = 0x00; glyph[4] = 0x00;
      break;
    case '0':
      glyph[0] = 0x3E; glyph[1] = 0x51; glyph[2] = 0x49; glyph[3] = 0x45; glyph[4] = 0x3E;
      break;
    case '1':
      glyph[0] = 0x00; glyph[1] = 0x42; glyph[2] = 0x7F; glyph[3] = 0x40; glyph[4] = 0x00;
      break;
    case '2':
      glyph[0] = 0x42; glyph[1] = 0x61; glyph[2] = 0x51; glyph[3] = 0x49; glyph[4] = 0x46;
      break;
    case '3':
      glyph[0] = 0x21; glyph[1] = 0x41; glyph[2] = 0x45; glyph[3] = 0x4B; glyph[4] = 0x31;
      break;
    case '4':
      glyph[0] = 0x18; glyph[1] = 0x14; glyph[2] = 0x12; glyph[3] = 0x7F; glyph[4] = 0x10;
      break;
    case '5':
      glyph[0] = 0x27; glyph[1] = 0x45; glyph[2] = 0x45; glyph[3] = 0x45; glyph[4] = 0x39;
      break;
    case '6':
      glyph[0] = 0x3C; glyph[1] = 0x4A; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x30;
      break;
    case '7':
      glyph[0] = 0x01; glyph[1] = 0x71; glyph[2] = 0x09; glyph[3] = 0x05; glyph[4] = 0x03;
      break;
    case '8':
      glyph[0] = 0x36; glyph[1] = 0x49; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x36;
      break;
    case '9':
      glyph[0] = 0x06; glyph[1] = 0x49; glyph[2] = 0x49; glyph[3] = 0x29; glyph[4] = 0x1E;
      break;
    case 'A':
      glyph[0] = 0x7E; glyph[1] = 0x11; glyph[2] = 0x11; glyph[3] = 0x11; glyph[4] = 0x7E;
      break;
    case 'B':
      glyph[0] = 0x7F; glyph[1] = 0x49; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x36;
      break;
    case 'C':
      glyph[0] = 0x3E; glyph[1] = 0x41; glyph[2] = 0x41; glyph[3] = 0x41; glyph[4] = 0x22;
      break;
    case 'D':
      glyph[0] = 0x7F; glyph[1] = 0x41; glyph[2] = 0x41; glyph[3] = 0x22; glyph[4] = 0x1C;
      break;
    case 'E':
      glyph[0] = 0x7F; glyph[1] = 0x49; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x41;
      break;
    case 'F':
      glyph[0] = 0x7F; glyph[1] = 0x09; glyph[2] = 0x09; glyph[3] = 0x09; glyph[4] = 0x01;
      break;
    case 'G':
      glyph[0] = 0x3E; glyph[1] = 0x41; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x7A;
      break;
    case 'H':
      glyph[0] = 0x7F; glyph[1] = 0x08; glyph[2] = 0x08; glyph[3] = 0x08; glyph[4] = 0x7F;
      break;
    case 'I':
      glyph[0] = 0x00; glyph[1] = 0x41; glyph[2] = 0x7F; glyph[3] = 0x41; glyph[4] = 0x00;
      break;
    case 'J':
      glyph[0] = 0x20; glyph[1] = 0x40; glyph[2] = 0x41; glyph[3] = 0x3F; glyph[4] = 0x01;
      break;
    case 'K':
      glyph[0] = 0x7F; glyph[1] = 0x08; glyph[2] = 0x14; glyph[3] = 0x22; glyph[4] = 0x41;
      break;
    case 'L':
      glyph[0] = 0x7F; glyph[1] = 0x40; glyph[2] = 0x40; glyph[3] = 0x40; glyph[4] = 0x40;
      break;
    case 'M':
      glyph[0] = 0x7F; glyph[1] = 0x02; glyph[2] = 0x0C; glyph[3] = 0x02; glyph[4] = 0x7F;
      break;
    case 'N':
      glyph[0] = 0x7F; glyph[1] = 0x04; glyph[2] = 0x08; glyph[3] = 0x10; glyph[4] = 0x7F;
      break;
    case 'O':
      glyph[0] = 0x3E; glyph[1] = 0x41; glyph[2] = 0x41; glyph[3] = 0x41; glyph[4] = 0x3E;
      break;
    case 'P':
      glyph[0] = 0x7F; glyph[1] = 0x09; glyph[2] = 0x09; glyph[3] = 0x09; glyph[4] = 0x06;
      break;
    case 'Q':
      glyph[0] = 0x3E; glyph[1] = 0x41; glyph[2] = 0x51; glyph[3] = 0x21; glyph[4] = 0x5E;
      break;
    case 'R':
      glyph[0] = 0x7F; glyph[1] = 0x09; glyph[2] = 0x19; glyph[3] = 0x29; glyph[4] = 0x46;
      break;
    case 'S':
      glyph[0] = 0x46; glyph[1] = 0x49; glyph[2] = 0x49; glyph[3] = 0x49; glyph[4] = 0x31;
      break;
    case 'T':
      glyph[0] = 0x01; glyph[1] = 0x01; glyph[2] = 0x7F; glyph[3] = 0x01; glyph[4] = 0x01;
      break;
    case 'U':
      glyph[0] = 0x3F; glyph[1] = 0x40; glyph[2] = 0x40; glyph[3] = 0x40; glyph[4] = 0x3F;
      break;
    case 'V':
      glyph[0] = 0x1F; glyph[1] = 0x20; glyph[2] = 0x40; glyph[3] = 0x20; glyph[4] = 0x1F;
      break;
    case 'W':
      glyph[0] = 0x3F; glyph[1] = 0x40; glyph[2] = 0x38; glyph[3] = 0x40; glyph[4] = 0x3F;
      break;
    case 'X':
      glyph[0] = 0x63; glyph[1] = 0x14; glyph[2] = 0x08; glyph[3] = 0x14; glyph[4] = 0x63;
      break;
    case 'Y':
      glyph[0] = 0x07; glyph[1] = 0x08; glyph[2] = 0x70; glyph[3] = 0x08; glyph[4] = 0x07;
      break;
    case 'Z':
      glyph[0] = 0x61; glyph[1] = 0x51; glyph[2] = 0x49; glyph[3] = 0x45; glyph[4] = 0x43;
      break;
    default:
      glyph[0] = 0x02; glyph[1] = 0x01; glyph[2] = 0x51; glyph[3] = 0x09; glyph[4] = 0x06;
      break;
  }
}

static const uint8_t OLED_GLYPH_YUN[32] = {
    0x00, 0x60, 0x60, 0x62, 0x62, 0x62, 0xE2, 0xE2, 0x62, 0x62, 0x62, 0x62, 0x62, 0x60, 0x60, 0x00,
    0x00, 0x00, 0x10, 0x38, 0x3C, 0x16, 0x11, 0x10, 0x10, 0x10, 0x16, 0x1C, 0x18, 0x30, 0x00, 0x00,
};
static const uint8_t OLED_GLYPH_TAI[32] = {
    0x00, 0x00, 0x60, 0x70, 0x38, 0x2C, 0x23, 0x21, 0x20, 0x20, 0x24, 0x28, 0x30, 0x60, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x3F, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x3F, 0x00, 0x00, 0x00,
};
static const uint8_t OLED_GLYPH_PIAN[32] = {
    0x00, 0xC0, 0x30, 0xFC, 0x06, 0x00, 0xFE, 0xD2, 0x52, 0xD2, 0x53, 0xD2, 0x52, 0x5E, 0xC0, 0x00,
    0x00, 0x00, 0x00, 0x3F, 0x08, 0x06, 0x7F, 0x7F, 0x02, 0x1F, 0x02, 0x1F, 0x02, 0x62, 0x3F, 0x00,
};
static const uint8_t OLED_GLYPH_CHA[32] = {
    0x00, 0x80, 0xA4, 0xA4, 0xA4, 0xA7, 0xE6, 0xBC, 0xA4, 0xA4, 0xA7, 0xA5, 0xA4, 0xA4, 0x84, 0x00,
    0x00, 0x30, 0x18, 0x2C, 0x26, 0x27, 0x24, 0x24, 0x24, 0x3C, 0x24, 0x24, 0x24, 0x20, 0x20, 0x00,
};
static const uint8_t OLED_GLYPH_DIAN[32] = {
    0x00, 0x00, 0xF8, 0x48, 0x48, 0x48, 0x48, 0xFF, 0x48, 0x48, 0x48, 0x48, 0xF8, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0F, 0x06, 0x06, 0x06, 0x06, 0x3F, 0x26, 0x26, 0x26, 0x26, 0x27, 0x20, 0x30, 0x00,
};
static const uint8_t OLED_GLYPH_YA[32] = {
    0x00, 0x00, 0xFF, 0xFF, 0x01, 0x21, 0x21, 0x21, 0xFD, 0xFD, 0x21, 0xA1, 0x21, 0x21, 0x00, 0x00,
    0x00, 0x18, 0x0F, 0x00, 0x10, 0x10, 0x10, 0x10, 0x1F, 0x1F, 0x10, 0x13, 0x12, 0x10, 0x10, 0x00,
};
static const uint8_t OLED_GLYPH_GONG[32] = {
    0x00, 0x04, 0x04, 0xFC, 0xFC, 0x04, 0x04, 0x10, 0x10, 0xFF, 0x7F, 0x10, 0x10, 0xF0, 0x70, 0x00,
    0x00, 0x08, 0x0C, 0x07, 0x07, 0x24, 0x64, 0x30, 0x0C, 0x07, 0x00, 0x20, 0x20, 0x3F, 0x00, 0x00,
};
static const uint8_t OLED_GLYPH_LV[32] = {
    0x00, 0x00, 0x1C, 0xB4, 0x84, 0x24, 0xBC, 0x6F, 0x26, 0x94, 0x94, 0x04, 0x94, 0x9C, 0x04, 0x00,
    0x00, 0x05, 0x05, 0x04, 0x04, 0x05, 0x05, 0x7F, 0x7F, 0x05, 0x05, 0x05, 0x04, 0x05, 0x04, 0x00,
};

static void OLED_ClearBuffer(void)
{
  memset(g_oled_buffer, 0, sizeof(g_oled_buffer));
}

static void OLED_FillBuffer(uint8_t pattern)
{
  memset(g_oled_buffer, pattern, sizeof(g_oled_buffer));
}

static void OLED_DrawChar(uint8_t x, uint8_t page, char c)
{
  uint8_t glyph[5];
  uint16_t base_index;
  uint8_t col;

  if (page >= OLED_PAGES || x >= OLED_WIDTH) {
    return;
  }

  OLED_GetGlyph5x7(c, glyph);
  base_index = (uint16_t)page * OLED_WIDTH + x;
  for (col = 0; col < 5 && (x + col) < OLED_WIDTH; ++col) {
    g_oled_buffer[base_index + col] = glyph[col];
  }
  if ((x + 5U) < OLED_WIDTH) {
    g_oled_buffer[base_index + 5U] = 0x00;
  }
}

static void OLED_DrawString(uint8_t x, uint8_t page, const char *text)
{
  while (*text != '\0' && x <= (OLED_WIDTH - 6U)) {
    OLED_DrawChar(x, page, *text++);
    x = (uint8_t)(x + 6U);
  }
}

static void OLED_DrawGlyph16(uint8_t x, uint8_t page, const uint8_t glyph[32])
{
  uint8_t col;

  if ((page + 1U) >= OLED_PAGES || x > (OLED_WIDTH - 16U)) {
    return;
  }

  for (col = 0; col < 16U; ++col) {
    g_oled_buffer[(uint16_t)page * OLED_WIDTH + x + col] = glyph[col];
    g_oled_buffer[(uint16_t)(page + 1U) * OLED_WIDTH + x + col] = glyph[16U + col];
  }
}

static void OLED_DrawChinese2(uint8_t x, uint8_t page, const uint8_t left[32], const uint8_t right[32])
{
  OLED_DrawGlyph16(x, page, left);
  OLED_DrawGlyph16((uint8_t)(x + 16U), page, right);
}

static HAL_StatusTypeDef OLED_WriteCommand(uint8_t cmd)
{
  uint8_t packet[2];
  packet[0] = 0x00;
  packet[1] = cmd;
  return HAL_I2C_Master_Transmit(&hi2c1, (uint16_t)(g_oled_addr7 << 1), packet, 2, 100);
}

static HAL_StatusTypeDef OLED_WriteData(const uint8_t *data, uint16_t len)
{
  uint8_t packet[17];

  packet[0] = 0x40;
  while (len > 0U) {
    uint16_t chunk = (len > 16U) ? 16U : len;
    memcpy(&packet[1], data, chunk);
    if (HAL_I2C_Master_Transmit(&hi2c1, (uint16_t)(g_oled_addr7 << 1), packet, (uint16_t)(chunk + 1U), 100) != HAL_OK) {
      return HAL_ERROR;
    }
    data += chunk;
    len = (uint16_t)(len - chunk);
  }
  return HAL_OK;
}

static HAL_StatusTypeDef OLED_InitAtAddress(uint8_t addr7)
{
  static const uint8_t init_seq[] = {
      0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40,
      0x8D, 0x14, 0x20, 0x02, 0xA1, 0xC8, 0xDA, 0x12,
      0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6,
      0x2E, 0xAF};
  uint16_t i;

  g_oled_addr7 = addr7;
  HAL_Delay(50);
  if (HAL_I2C_IsDeviceReady(&hi2c1, (uint16_t)(addr7 << 1), 2, 50) != HAL_OK) {
    return HAL_ERROR;
  }

  for (i = 0; i < (sizeof(init_seq) / sizeof(init_seq[0])); ++i) {
    if (OLED_WriteCommand(init_seq[i]) != HAL_OK) {
      return HAL_ERROR;
    }
  }

  g_oled_ok = 1;

  /* Full-on test frame so we can confirm the panel is physically lighting. */
  OLED_WriteCommand(0xA5);
  OLED_WriteCommand(0xAF);
  HAL_Delay(180);
  OLED_WriteCommand(0xA4);
  OLED_FillBuffer(0xFF);
  OLED_Refresh();
  HAL_Delay(180);

  OLED_ClearBuffer();
  OLED_DrawString(0, 0, "BOOT");
  OLED_DrawString(0, 1, "OLED OK");
  OLED_DrawString(0, 2, "ADDR");
  if (addr7 == OLED_I2C_ADDR_ALT) {
    OLED_DrawString(30, 2, "3D");
  } else {
    OLED_DrawString(30, 2, "3C");
  }
  OLED_Refresh();
  return HAL_OK;
}

static uint8_t OLED_ScanAndInit(void)
{
  if (OLED_InitAtAddress(OLED_I2C_ADDR_DEFAULT) == HAL_OK) {
    return 1;
  }
  if (OLED_InitAtAddress(OLED_I2C_ADDR_ALT) == HAL_OK) {
    return 1;
  }

  g_oled_ok = 0;
  g_oled_addr7 = OLED_I2C_ADDR_DEFAULT;
  return 0;
}

static void OLED_Refresh(void)
{
  uint8_t page;

  if (!g_oled_ok) {
    return;
  }

  for (page = 0; page < OLED_PAGES; ++page) {
    uint8_t column = OLED_COLUMN_OFFSET;
    if (OLED_WriteCommand((uint8_t)(0xB0U | page)) != HAL_OK ||
        OLED_WriteCommand((uint8_t)(0x00U | (column & 0x0FU))) != HAL_OK ||
        OLED_WriteCommand((uint8_t)(0x10U | ((column >> 4U) & 0x0FU))) != HAL_OK ||
        OLED_WriteData(&g_oled_buffer[(uint16_t)page * OLED_WIDTH], OLED_WIDTH) != HAL_OK) {
      g_oled_ok = 0;
      g_control.flags |= FAULT_OLED;
      return;
    }
  }
}

static void OLED_UpdateStatus(void)
{
  char line[24];
  char status_line[24];
  const char *mode = "CAM";
  const char *fault_text = "OK";
  uint32_t voltage_mv = g_sensor.pv_power.bus_mv;
  int32_t current_ma = g_sensor.pv_power.current_ma;
  int32_t power_mw = g_sensor.pv_power.power_mw;
  char current_sign = (current_ma < 0) ? '-' : '+';

  if (!g_oled_ok) {
    return;
  }

  if (g_control.mode == TRACK_MODE_MANUAL) {
    mode = "MAN";
  } else if (g_control.mode == TRACK_MODE_PARK) {
    mode = "PRK";
  }

  if (g_control.flags & FAULT_LINK_LOST) {
    fault_text = "LINK";
  } else if (g_control.flags & FAULT_INA226) {
    fault_text = "INA";
  } else if (g_control.flags & FAULT_OLED) {
    fault_text = "OLED";
  }

  OLED_ClearBuffer();

  OLED_DrawString(0, 0, "PV PANEL");

  snprintf(
      line,
      sizeof(line),
      "V:%2lu.%02luV I:%c%lu.%02luA",
      (unsigned long)(voltage_mv / 1000U),
      (unsigned long)((voltage_mv % 1000U) / 10U),
      current_sign,
      (unsigned long)(AbsLong(current_ma) / 1000U),
      (unsigned long)((AbsLong(current_ma) % 1000U) / 10U));
  OLED_DrawString(0, 2, line);

  snprintf(
      line,
      sizeof(line),
      "P:%2lu.%02luW S:%s",
      (unsigned long)(AbsLong(power_mw) / 1000U),
      (unsigned long)((AbsLong(power_mw) % 1000U) / 10U),
      fault_text);
  OLED_DrawString(0, 4, line);

  snprintf(
      status_line,
      sizeof(status_line),
      "PT:%03d/%03d %s",
      g_control.pan_angle,
      g_control.tilt_angle,
      mode);
  OLED_DrawString(0, 6, status_line);

  OLED_Refresh();
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
  HAL_Init();
  SystemClock_Config();

  MX_GPIO_Init();
  MX_I2C1_Init();
  MX_TIM3_Init();
  MX_USART1_UART_Init();

  /* USER CODE BEGIN 2 */
  HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_1);
  HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_2);
  HAL_UART_Receive_IT(&huart1, &uart_rx_byte, 1);

  g_control.last_cmd_ms = HAL_GetTick();
  Control_SetServo(SERVO_CENTER_ANGLE, SERVO_CENTER_ANGLE);

  if (!INA226_Init()) {
    g_control.flags |= FAULT_INA226;
  }
  if (!OLED_ScanAndInit()) {
    g_control.flags |= FAULT_OLED;
  } else {
    g_control.flags &= ~FAULT_OLED;
  }
  OLED_UpdateStatus();

  UART_Printf("BOOT,stm32=c8t6,mode=CAM,cmd=TRACK_dxdy,servo=MG90S,power=INA226_PV\r\n");
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  uint32_t last_sensor_ms = 0;
  uint32_t last_status_ms = 0;
  while (1)
  {
    if (uart_line_ready) {
      char line_copy[UART_RX_LINE_MAX];
      __disable_irq();
      strncpy(line_copy, uart_line, sizeof(line_copy));
      line_copy[sizeof(line_copy) - 1] = '\0';
      uart_line_ready = 0;
      uart_line_len = 0;
      __enable_irq();
      UART_ProcessLine(line_copy);
    }

    uint32_t now = HAL_GetTick();
    if (now - last_sensor_ms >= SENSOR_PERIOD_MS) {
      last_sensor_ms = now;
      Sensors_Update();
      Control_FailsafeCheck();
    }

    if (now - last_status_ms >= STATUS_PERIOD_MS) {
      last_status_ms = now;
      Status_Send();
      OLED_UpdateStatus();
      HAL_GPIO_TogglePin(LED_PORT, LED_PIN);
    }
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
  if (huart->Instance == USART1) {
    char c = (char)uart_rx_byte;
    if (c == '\n' || c == '\r') {
      if (uart_line_len > 0) {
        uart_line[uart_line_len] = '\0';
        uart_line_ready = 1;
      }
    } else if (!uart_line_ready) {
      if (uart_line_len < UART_RX_LINE_MAX - 1) {
        uart_line[uart_line_len++] = c;
      } else {
        uart_line_len = 0;
      }
    }
    HAL_UART_Receive_IT(&huart1, &uart_rx_byte, 1);
  }
}

static void UART_Printf(const char *fmt, ...)
{
  char buf[192];
  va_list args;
  va_start(args, fmt);
  int len = vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);

  if (len < 0) {
    return;
  }
  if (len >= (int)sizeof(buf)) {
    len = sizeof(buf) - 1;
  }
  HAL_UART_Transmit(&huart1, (uint8_t *)buf, (uint16_t)len, 100);
}

static char UART_ToUpperAscii(char c)
{
  if (c >= 'a' && c <= 'z') {
    return (char)(c - 'a' + 'A');
  }
  return c;
}

static uint8_t UART_NormalizeLine(char *line)
{
  char *src = line;
  char *dst = line;

  while (*src == ' ' || *src == '\t') {
    ++src;
  }

  while (*src != '\0') {
    char c = *src++;
    if (c == '\r' || c == '\n') {
      break;
    }
    *dst++ = UART_ToUpperAscii(c);
  }

  while (dst > line && (dst[-1] == ' ' || dst[-1] == '\t')) {
    --dst;
  }
  *dst = '\0';
  return line[0] != '\0';
}

static uint8_t UART_ParseInt(const char *text, int *value)
{
  char *end = NULL;
  long parsed = strtol(text, &end, 10);

  if (end == text) {
    return 0;
  }
  while (*end == ' ' || *end == '\t') {
    ++end;
  }
  if (*end != '\0' || parsed < -32768L || parsed > 32767L) {
    return 0;
  }

  *value = (int)parsed;
  return 1;
}

static uint8_t UART_ParseIntPair(const char *text, int *first, int *second)
{
  char *end = NULL;
  long parsed_first = strtol(text, &end, 10);
  long parsed_second = 0;

  if (end == text) {
    return 0;
  }
  while (*end == ' ' || *end == '\t') {
    ++end;
  }
  if (*end != ',') {
    return 0;
  }

  text = end + 1;
  while (*text == ' ' || *text == '\t') {
    ++text;
  }
  parsed_second = strtol(text, &end, 10);
  if (end == text) {
    return 0;
  }
  while (*end == ' ' || *end == '\t') {
    ++end;
  }
  if (*end != '\0' ||
      parsed_first < -32768L || parsed_first > 32767L ||
      parsed_second < -32768L || parsed_second > 32767L) {
    return 0;
  }

  *first = (int)parsed_first;
  *second = (int)parsed_second;
  return 1;
}

static void UART_ProcessLine(char *line)
{
  if (!UART_NormalizeLine(line)) {
    UART_Printf("ERR,EMPTY\r\n");
    return;
  }

  if (strcmp(line, "PING") == 0) {
    Control_MarkCommandSeen();
    UART_Printf("OK,PONG\r\n");
    return;
  }

  if (strcmp(line, "GET") == 0) {
    Control_MarkCommandSeen();
    Sensors_Update();
    Status_Send();
    OLED_UpdateStatus();
    return;
  }

  if (strcmp(line, "I2CSCAN") == 0 || strcmp(line, "PWRSCAN") == 0) {
    uint8_t ok = 0;
    uint8_t oled_ok = 0;
    Control_MarkCommandSeen();
    ok = INA226_ScanAndInit();
    oled_ok = OLED_ScanAndInit();
    if (ok) {
      g_control.flags &= ~FAULT_INA226;
    } else {
      g_control.flags |= FAULT_INA226;
    }
    if (oled_ok) {
      g_control.flags &= ~FAULT_OLED;
    } else {
      g_control.flags |= FAULT_OLED;
    }
    UART_Printf("OK,I2CSCAN,ina=%u,addr=0x%02X,mask=0x%04X,oled=%u,oled_addr=0x%02X\r\n",
                ok, g_ina226_addr7, g_ina226_scan_mask, oled_ok, g_oled_addr7);
    OLED_UpdateStatus();
    return;
  }

  if (strcmp(line, "CAM") == 0 || strcmp(line, "MODE,CAM") == 0 || strcmp(line, "AUTO") == 0) {
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_CAM;
    OLED_UpdateStatus();
    UART_Printf("OK,MODE,CAM,pan=%d,tilt=%d\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  if (strcmp(line, "MANUAL") == 0 || strcmp(line, "MODE,MANUAL") == 0) {
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_MANUAL;
    OLED_UpdateStatus();
    UART_Printf("OK,MODE,MANUAL,pan=%d,tilt=%d\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  if (strcmp(line, "HOLD") == 0) {
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_MANUAL;
    OLED_UpdateStatus();
    UART_Printf("OK,HOLD,pan=%d,tilt=%d,mode=MANUAL\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  if (strcmp(line, "PARK") == 0 || strcmp(line, "STOP") == 0) {
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_PARK;
    Control_Park();
    OLED_UpdateStatus();
    UART_Printf("OK,PARK,pan=%d,tilt=%d,mode=PARK\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  if (strncmp(line, "TRACK,", 6) == 0) {
    int dx = 0;
    int dy = 0;
    if (UART_ParseIntPair(line + 6, &dx, &dy)) {
      Control_MarkCommandSeen();
      g_control.mode = TRACK_MODE_CAM;
      Control_ApplyCameraOffset(dx, dy);
      OLED_UpdateStatus();
      UART_Printf("OK,TRACK,dx=%d,dy=%d,pan=%d,tilt=%d\r\n",
                  g_control.last_dx, g_control.last_dy, g_control.pan_angle, g_control.tilt_angle);
    } else {
      UART_Printf("ERR,BAD_TRACK\r\n");
    }
    return;
  }

  if (strncmp(line, "SERVO,", 6) == 0) {
    int pan = SERVO_CENTER_ANGLE;
    int tilt = SERVO_CENTER_ANGLE;
    if (UART_ParseIntPair(line + 6, &pan, &tilt)) {
      Control_MarkCommandSeen();
      g_control.mode = TRACK_MODE_MANUAL;
      Control_SetServo(pan, tilt);
      OLED_UpdateStatus();
      UART_Printf("OK,SERVO,pan=%d,tilt=%d,mode=MANUAL\r\n", g_control.pan_angle, g_control.tilt_angle);
    } else {
      UART_Printf("ERR,BAD_SERVO\r\n");
    }
    return;
  }

  if (strncmp(line, "STEP,", 5) == 0) {
    int pan_delta = 0;
    int tilt_delta = 0;
    if (UART_ParseIntPair(line + 5, &pan_delta, &tilt_delta)) {
      Control_MarkCommandSeen();
      pan_delta = ClampInt(pan_delta, -SERVO_STEP_MAX_DELTA, SERVO_STEP_MAX_DELTA);
      tilt_delta = ClampInt(tilt_delta, -SERVO_STEP_MAX_DELTA, SERVO_STEP_MAX_DELTA);
      g_control.mode = TRACK_MODE_MANUAL;
      Control_SetServo(g_control.pan_angle + pan_delta, g_control.tilt_angle + tilt_delta);
      OLED_UpdateStatus();
      UART_Printf("OK,STEP,dpan=%d,dtilt=%d,pan=%d,tilt=%d,mode=MANUAL\r\n",
                  pan_delta, tilt_delta, g_control.pan_angle, g_control.tilt_angle);
    } else {
      UART_Printf("ERR,BAD_STEP\r\n");
    }
    return;
  }

  if (strncmp(line, "PAN,", 4) == 0) {
    int pan = 0;
    if (!UART_ParseInt(line + 4, &pan)) {
      UART_Printf("ERR,BAD_PAN\r\n");
      return;
    }
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_MANUAL;
    Control_SetServo(pan, g_control.tilt_angle);
    OLED_UpdateStatus();
    UART_Printf("OK,PAN,pan=%d,tilt=%d,mode=MANUAL\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  if (strncmp(line, "TILT,", 5) == 0) {
    int tilt = 0;
    if (!UART_ParseInt(line + 5, &tilt)) {
      UART_Printf("ERR,BAD_TILT\r\n");
      return;
    }
    Control_MarkCommandSeen();
    g_control.mode = TRACK_MODE_MANUAL;
    Control_SetServo(g_control.pan_angle, tilt);
    OLED_UpdateStatus();
    UART_Printf("OK,TILT,pan=%d,tilt=%d,mode=MANUAL\r\n", g_control.pan_angle, g_control.tilt_angle);
    return;
  }

  UART_Printf("ERR,BAD_CMD,%s\r\n", line);
}

static void Control_ApplyCameraOffset(int dx, int dy)
{
  int pan_delta = 0;
  int tilt_delta = 0;

  g_control.last_dx = dx;
  g_control.last_dy = dy;

  if (AbsInt(dx) > CAM_DEADBAND_PX) {
    pan_delta = dx / CAM_PIXELS_PER_STEP;
    if (pan_delta == 0) {
      pan_delta = (dx > 0) ? 1 : -1;
    }
    pan_delta = ClampInt(pan_delta, -CAM_MAX_STEP_DEG, CAM_MAX_STEP_DEG);
#if PAN_REVERSE
    pan_delta = -pan_delta;
#endif
  }

  if (AbsInt(dy) > CAM_DEADBAND_PX) {
    tilt_delta = dy / CAM_PIXELS_PER_STEP;
    if (tilt_delta == 0) {
      tilt_delta = (dy > 0) ? 1 : -1;
    }
    tilt_delta = ClampInt(tilt_delta, -CAM_MAX_STEP_DEG, CAM_MAX_STEP_DEG);
#if TILT_REVERSE
    tilt_delta = -tilt_delta;
#endif
  }

  if (pan_delta != 0 || tilt_delta != 0) {
    Control_SetServo(g_control.pan_angle + pan_delta, g_control.tilt_angle + tilt_delta);
  }
}

static void Control_SetServo(int pan_angle, int tilt_angle)
{
  g_control.pan_angle = ClampInt(pan_angle, SERVO_PAN_MIN_ANGLE, SERVO_PAN_MAX_ANGLE);
  g_control.tilt_angle = ClampInt(tilt_angle, SERVO_TILT_MIN_ANGLE, SERVO_TILT_MAX_ANGLE);

  __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_1, Servo_AngleToPulseUs(g_control.pan_angle));
  __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_2, Servo_AngleToPulseUs(g_control.tilt_angle));
}

static void Control_Park(void)
{
  Control_SetServo(SERVO_CENTER_ANGLE, SERVO_CENTER_ANGLE);
}

static void Control_MarkCommandSeen(void)
{
  g_control.last_cmd_ms = HAL_GetTick();
  g_control.flags &= ~FAULT_LINK_LOST;
}

static void Control_FailsafeCheck(void)
{
  uint32_t now = HAL_GetTick();
  if (now - g_control.last_cmd_ms > LINK_TIMEOUT_MS) {
    g_control.flags |= FAULT_LINK_LOST;
  }
}

static void Sensors_Update(void)
{
  g_sensor.pv_power = INA226_ReadPvPower();
  if (g_sensor.pv_power.ok) {
    g_control.flags &= ~FAULT_INA226;
  } else {
    g_control.flags |= FAULT_INA226;
  }
}

static void Status_Send(void)
{
  const char *mode = "CAM";
  if (g_control.mode == TRACK_MODE_MANUAL) {
    mode = "MANUAL";
  } else if (g_control.mode == TRACK_MODE_PARK) {
    mode = "PARK";
  }

  UART_Printf(
      "STAT,ms=%lu,mode=%s,pan=%d,tilt=%d,dx=%d,dy=%d,pv_mv=%u,pv_ma=%d,pv_mw=%ld,flags=%lu,ina_addr=0x%02X\r\n",
      HAL_GetTick(),
      mode,
      g_control.pan_angle,
      g_control.tilt_angle,
      g_control.last_dx,
      g_control.last_dy,
      g_sensor.pv_power.bus_mv,
      g_sensor.pv_power.current_ma,
      g_sensor.pv_power.power_mw,
      g_control.flags,
      g_ina226_addr7);
}

static HAL_StatusTypeDef INA226_WriteReg(uint8_t reg, uint16_t value)
{
  uint8_t data[2];
  data[0] = (uint8_t)(value >> 8);
  data[1] = (uint8_t)(value & 0xFF);
  return HAL_I2C_Mem_Write(&hi2c1, (uint16_t)(g_ina226_addr7 << 1), reg, I2C_MEMADD_SIZE_8BIT, data, 2, 100);
}

static HAL_StatusTypeDef INA226_ReadReg(uint8_t reg, uint16_t *value)
{
  uint8_t data[2] = {0};
  HAL_StatusTypeDef ret = HAL_I2C_Mem_Read(&hi2c1, (uint16_t)(g_ina226_addr7 << 1), reg, I2C_MEMADD_SIZE_8BIT, data, 2, 100);
  if (ret == HAL_OK) {
    *value = ((uint16_t)data[0] << 8) | data[1];
  }
  return ret;
}

static uint8_t INA226_ProbeAddress(uint8_t addr7)
{
  uint8_t previous_addr = g_ina226_addr7;
  uint16_t config = 0;

  g_ina226_addr7 = addr7;
  if (HAL_I2C_IsDeviceReady(&hi2c1, (uint16_t)(addr7 << 1), 2, 50) != HAL_OK) {
    g_ina226_addr7 = previous_addr;
    return 0;
  }

  if (INA226_WriteReg(0x00, 0x4127) != HAL_OK) {
    g_ina226_addr7 = previous_addr;
    return 0;
  }
  HAL_Delay(10);

  if (INA226_ReadReg(0x00, &config) != HAL_OK) {
    g_ina226_addr7 = previous_addr;
    return 0;
  }

  (void)config;
  return 1;
}

static uint8_t INA226_ScanAndInit(void)
{
  uint8_t addr;

  g_ina226_scan_mask = 0;
  for (addr = INA226_I2C_ADDR_MIN; addr <= INA226_I2C_ADDR_MAX; ++addr) {
    if (INA226_ProbeAddress(addr)) {
      g_ina226_scan_mask |= (uint16_t)(1U << (addr - INA226_I2C_ADDR_MIN));
      return 1;
    }
  }

  g_ina226_addr7 = INA226_I2C_ADDR_DEFAULT;
  return 0;
}

static uint8_t INA226_Init(void)
{
  return INA226_ScanAndInit();
}

static PvPowerSample INA226_ReadPvPower(void)
{
  PvPowerSample sample = {0};
  uint16_t raw_bus = 0;
  uint16_t raw_shunt = 0;

  if (INA226_ReadReg(0x02, &raw_bus) != HAL_OK || INA226_ReadReg(0x01, &raw_shunt) != HAL_OK) {
    if (INA226_ScanAndInit() &&
        INA226_ReadReg(0x02, &raw_bus) == HAL_OK &&
        INA226_ReadReg(0x01, &raw_shunt) == HAL_OK) {
      sample.ok = 1;
    } else {
      sample.ok = 0;
      return sample;
    }
  } else {
    sample.ok = 1;
  }

  if (!sample.ok) {
    sample.ok = 0;
    return sample;
  }

  int16_t shunt_raw_signed = (int16_t)raw_shunt;
  float bus_v = raw_bus * 0.00125f;
  float shunt_v = shunt_raw_signed * 0.0000025f;
  float current_a = shunt_v / INA226_SHUNT_OHMS;

  sample.bus_mv = (uint16_t)(bus_v * 1000.0f);
  sample.current_ma = (int16_t)(current_a * 1000.0f);
  sample.power_mw = (int32_t)(bus_v * current_a * 1000.0f);
  return sample;
}
/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __disable_irq();
  while (1)
  {
    HAL_GPIO_TogglePin(LED_PORT, LED_PIN);
    HAL_Delay(120);
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  (void)file;
  (void)line;
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
