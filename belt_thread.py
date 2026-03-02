import serial
import time
import threading
import queue

class Belt_Serial(threading.Thread):
    def __init__(self,port = 'COM3', baudrate = 9600):
        super().__init__()
        self.daemon = True

        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.running = False

        self.cmd_queue = queue.Queue()

