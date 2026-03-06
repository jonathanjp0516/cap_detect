import serial
import time
import queue
from PyQt5.QtCore import QThread, pyqtSignal

class Belt_Serial(QThread):
    status_signal = pyqtSignal(str)
    data_received_signal = pyqtSignal(str)

    def __init__(self, port='COM6', baudrate=9600):
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.cmd_queue = queue.Queue()
        self.running = False

    def run(self):
        """執行緒啟動後自動執行，處理連線與傳輸迴圈"""
        self.status_signal.emit(f"嘗試連接 {self.port}...")

        try:
            # timeout 設為 0.1，避免阻擋後續的檢查
            self.ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
            time.sleep(2)  # 等待 Arduino 重新啟動
            self.running = True
            self.status_signal.emit("序列埠連接成功！")
        except Exception as e:
            self.status_signal.emit(f"連接失敗: {e}")
            return  # 連線失敗就結束執行緒

        while self.running:
            try:
                # in_waiting 可以檢查緩衝區有沒有資料，有資料才讀，避免卡死
                if self.ser.in_waiting > 0:
                    # 讀取一行，解碼為字串，並去除頭尾的換行符號
                    line = self.ser.readline().decode('utf-8').strip()
                    if line:
                        self.data_received_signal.emit(line)  # 把資料傳給 GUI
            except Exception as e:
                self.status_signal.emit(f"讀取錯誤: {e}")

            try:
                # 檢查佇列是否有 GUI 傳來的指令
                # get_nowait() 不會阻塞，沒東西就直接觸發 queue.Empty 例外
                cmd = self.cmd_queue.get_nowait()

                if cmd == 'q':
                    self.running = False
                else:
                    # 將字串轉換為 bytes 並送出
                    self.ser.write(cmd.encode('utf-8'))
                    self.status_signal.emit(f"已傳送: {cmd}")

            except queue.Empty:
                pass  # 佇列沒指令，忽略
            except Exception as e:
                self.status_signal.emit(f"傳輸錯誤: {e}")

            # 稍微暫停，避免吃滿 CPU 效能
            time.sleep(0.01)

            # 迴圈結束，清理資源
        if self.ser and self.ser.is_open:
            self.ser.close()
            self.status_signal.emit("序列埠已安全關閉。")

    def send_command(self, cmd_str):
        """[公開方法] 供外部 GUI 呼叫，將指令放入佇列"""
        self.cmd_queue.put(cmd_str)

    def stop(self):
        """[公開方法] 供外部 GUI 呼叫，安全關閉執行緒"""
        self.running = False
        self.send_command('q')  # 塞入退出指令確保迴圈解鎖