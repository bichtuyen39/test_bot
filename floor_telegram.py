# -*- coding: utf-8 -*-
import os
import configparser
import ccxt.async_support as ccxt
from telegram import Bot
import logging
import sys
import asyncio
from pathlib import Path
import yaml

# Thiết lập logging với mã hóa UTF-8
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('bot_phantich.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

def load_cfg(config_file='floor_telegram.txt'):
    """Tải cấu hình từ file floor_telegram.txt."""
    config = configparser.ConfigParser()
    caller_dir = os.getcwd()  # Lấy thư mục hiện tại
    config_path = os.path.join(caller_dir, config_file)
    
    if not os.path.exists(config_path):
        logger.error(f"Không tìm thấy file cấu hình tại {config_path}")
        return None
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config.read_file(f)
        logger.info("Cấu hình đã được tải thành công")
        return config['DEFAULT']
    except Exception as e:
        logger.error(f"Lỗi tải cấu hình: {str(e)}")
        return None

def load_symbols(config_file='floor_telegram.txt'):
    """Tải danh sách coin và khung thời gian từ file YAML."""
    config = load_cfg(config_file)
    if not config:
        return [], ['1h'], 0.03, {
            '1m': 0.025, '5m': 0.016, '15m': 0.02, '30m': 0.03,
            '1h': 0.03, '2h': 0.06, '4h': 0.06, '1d': 0.07, '1w': 0.1
        }, 0.8, {
            '1m': 15, '5m': 15, '15m': 10, '30m': 15,
            '1h': 20, '2h': 20, '4h': 10, '1d': 30, '1w': 60
        }
    
    base_dir = Path(config.get('BASE_DIR', 'C:/test'))
    coinlist_file = base_dir / config.get('COINLIST_FILE', 'danhsachcoins_modem_1.0.yaml')
    
    try:
        with open(coinlist_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
            symbols = data.get('danhsachcoins', [])
            timeframes = [tf if tf != '15p' else '15m' for tf in data.get('timeframes', ['1h'])]
            valid_timeframes = ['1m', '5m', '15m', '30m', '1h', '2h', '4h', '1d', '1w']
            if not all(tf in valid_timeframes for tf in timeframes):
                raise ValueError(f"Khung thời gian không hợp lệ: {timeframes}")
            sr_config = data.get('sr_config', {})
            sr_threshold = float(sr_config.get('SR_THRESHOLD', 0.03))
            volume_threshold = float(sr_config.get('VOLUME_THRESHOLD_RATIO', 0.8))
            reversal_thresholds = {
                '1m': float(sr_config.get('REVERSAL_1m', 0.025)),
                '5m': float(sr_config.get('REVERSAL_5m', 0.016)),
                '15m': float(sr_config.get('REVERSAL_15m', 0.02)),
                '30m': float(sr_config.get('REVERSAL_30m', 0.03)),
                '1h': float(sr_config.get('REVERSAL_1h', 0.03)),
                '2h': float(sr_config.get('REVERSAL_2h', 0.06)),
                '4h': float(sr_config.get('REVERSAL_4h', 0.06)),
                '1d': float(sr_config.get('REVERSAL_1d', 0.07)),
                '1w': float(sr_config.get('REVERSAL_1w', 0.1))
            }
            window_map = data.get('window_map', {
                '1m': 15, '5m': 15, '15m': 10, '30m': 15,
                '1h': 20, '2h': 20, '4h': 10, '1d': 30, '1w': 60
            })
            logger.info(f"Symbols: {symbols}, Khung thời gian: {timeframes}, SR_THRESHOLD: {sr_threshold}, Volume_THRESHOLD: {volume_threshold}, Window Map: {window_map}")
            return symbols, timeframes, sr_threshold, reversal_thresholds, volume_threshold, window_map
    except Exception as e:
        logger.error(f"Lỗi khi tải danh sách coin: {e}")
        return [], ['1h'], 0.03, {
            '1m': 0.025, '5m': 0.016, '15m': 0.02, '30m': 0.03,
            '1h': 0.03, '2h': 0.06, '4h': 0.06, '1d': 0.07, '1w': 0.1
        }, 0.8, {
            '1m': 15, '5m': 15, '15m': 10, '30m': 15,
            '1h': 20, '2h': 20, '4h': 10, '1d': 30, '1w': 60
        }

async def login_exchange_and_notify(exchange_id='binance', config_file='floor_telegram.txt'):
    """Đăng nhập vào sàn giao dịch và gửi thông báo qua Telegram khi thành công."""
    config = load_cfg(config_file)
    if not config:
        return {"status": "error", "message": "Không thể tải cấu hình"}

    try:
        # Khởi tạo sàn giao dịch
        exchange_class = getattr(ccxt, exchange_id)
        exchange = exchange_class({
            'apiKey': config['BINANCE_API_KEY'],
            'secret': config['BINANCE_API_SECRET'],
            'enableRateLimit': True
        })
        
        # Kiểm tra kết nối bằng cách lấy số dư
        balance = await exchange.fetch_balance()
        
        # Khởi tạo Telegram bot
        bot = Bot(token=config['TELEGRAM_BOT_TOKEN'])
        chat_id = config['TELEGRAM_CHAT_ID']
        
        # Gửi thông báo thành công (API đồng bộ)
        thong_bao = config.get('THONG_BAO', f'Đăng nhập thành công vào {exchange_id}!')
        bot.send_message(chat_id=chat_id, text=thong_bao)
        
        await exchange.close()
        return {"status": "success", "message": thong_bao, "balance": balance['total']}
    except Exception as e:
        logger.error(f"Lỗi đăng nhập {exchange_id}: {str(e)}")
        return {"status": "error", "message": str(e)}
    finally:
        if 'exchange' in locals():
            await exchange.close()

if __name__ == "__main__":
    # Ví dụ chạy các hàm
    cfg = load_cfg('floor_telegram.txt')
    print(cfg)
    
    symbols, timeframes, _, _, _, _ = load_symbols('floor_telegram.txt')
    print(symbols, timeframes)
    
    result = asyncio.run(login_exchange_and_notify('binance', 'floor_telegram.txt'))
    print(result)