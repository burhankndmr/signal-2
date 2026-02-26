import numpy as np
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import messagebox, filedialog
from scipy.signal import get_window
import matplotlib.pyplot as plt

class DTMFSystem:
    def __init__(self):
        self.fs = 44100  
        self.duration = 0.05  # 50 ms sabit süre [cite: 41]
        self.t = np.linspace(0, self.duration, int(self.fs * self.duration), endpoint=False)
        self.chars = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ "
        self.freq_map = {}
        self._generate_freq_pairs()

    def _generate_freq_pairs(self):
        # 30 karakter için frekans çiftleri atama [cite: 40]
        low_freqs = np.linspace(400, 900, 6)
        high_freqs = np.linspace(1000, 1500, 5)
        idx = 0
        for f_low in low_freqs:
            for f_high in high_freqs:
                if idx < len(self.chars):
                    self.freq_map[self.chars[idx]] = (f_low, f_high)
                    idx += 1

    def generate_tone(self, char):
        if char in self.freq_map:
            f1, f2 = self.freq_map[char]
            # Sentez Formülü: s(t) = sin(2πf1t) + sin(2πf2t) [cite: 42]
            tone = np.sin(2 * np.pi * f1 * self.t) + np.sin(2 * np.pi * f2 * self.t)
            return tone / np.max(np.abs(tone)) * 0.5
        return None

    def goertzel(self, signal, target_freq):
        # Goertzel Algoritması (Verimli frekans tespiti) [cite: 58]
        N = len(signal)
        k = int(0.5 + (N * target_freq / self.fs))
        omega = (2 * np.pi * k) / N
        cosine = np.cos(omega)
        coeff = 2 * cosine
        s_prev, s_prev2 = 0, 0
        for x in signal:
            s = x + coeff * s_prev - s_prev2
            s_prev2, s_prev = s_prev, s
        return s_prev2**2 + s_prev**2 - coeff * s_prev * s_prev2

    def decode_signal(self, signal):
        # Hamming penceresi ile sızıntı önleme [cite: 63]
        window = get_window('hamming', len(self.t))
        num_samples = len(self.t)
        decoded_text = ""
        for i in range(0, len(signal), num_samples):
            chunk = signal[i:i+num_samples]
            if len(chunk) < num_samples: break
            chunk = chunk * window 
            best_char, max_p = "?", -1
            for char, (f1, f2) in self.freq_map.items():
                p = self.goertzel(chunk, f1) + self.goertzel(chunk, f2)
                if p > max_p: max_p, best_char = p, char
            decoded_text += best_char
        return decoded_text

class App:
    def __init__(self, root):
        self.dtmf = DTMFSystem()
        self.recorded_signal = np.array([], dtype=np.float32)
        
        root.title("COE216 DTMF Lab - Signal Visualizer")
        root.geometry("700x750")

        self.display = tk.Entry(root, font=("Arial", 24), justify='center', borderwidth=5)
        self.display.pack(pady=20, padx=20, fill='x')

        key_frame = tk.Frame(root)
        key_frame.pack(pady=10)

        for i, char in enumerate(self.dtmf.chars):
            btn_text = "SPACE" if char == " " else char
            tk.Button(key_frame, text=btn_text, width=8, height=2, font=("Arial", 9, "bold"),
                      command=lambda c=char: self.key_pressed(c)).grid(row=i//5, column=i%5, padx=2, pady=2)

        action_frame = tk.Frame(root)
        action_frame.pack(pady=20)

        # Yeni Fonksiyonel Butonlar
        tk.Button(action_frame, text="TÜMÜNÜ ÇAL", bg="#ffffcc", width=18, command=self.play_full).grid(row=0, column=0, padx=5)
        tk.Button(action_frame, text="SİNYALİ GÖSTER", bg="#e6ccff", width=18, command=self.plot_signal).grid(row=0, column=1, padx=5)
        tk.Button(action_frame, text="WAV KAYDET", bg="#ccffcc", width=18, command=self.save_wav).grid(row=1, column=0, padx=5, pady=10)
        tk.Button(action_frame, text="WAV ÇÖZ", bg="#ccebff", width=18, command=self.decode_file).grid(row=1, column=1, padx=5, pady=10)
        tk.Button(action_frame, text="TEMİZLE", bg="#ffcccc", width=18, command=self.clear_all).grid(row=2, column=0, columnspan=2, pady=5)

    def key_pressed(self, char):
        tone = self.dtmf.generate_tone(char)
        if tone is not None:
            sd.play(tone, self.dtmf.fs)
            self.display.insert(tk.END, char)
            self.recorded_signal = np.concatenate((self.recorded_signal, tone))

    def play_full(self):
        if len(self.recorded_signal) > 0:
            sd.play(self.recorded_signal, self.dtmf.fs) # Tüm metni ardışık çalar 
        else:
            messagebox.showwarning("Uyarı", "Çalacak bir sinyal yok!")

    def plot_signal(self):
        if len(self.recorded_signal) == 0:
            messagebox.showwarning("Uyarı", "Görselleştirecek sinyal yok!")
            return
        
        plt.figure(figsize=(10, 4))
        plt.plot(self.recorded_signal[:5000]) # İlk kısımları daha net görmek için limitliyoruz
        plt.title("Üretilen DTMF Sinyali (Zaman Domeni)")
        plt.xlabel("Örnek Sayısı (n)")
        plt.ylabel("Genlik")
        plt.grid(True)
        plt.show() # Sinyali grafik olarak gösterir 

    def clear_all(self):
        self.display.delete(0, tk.END)
        self.recorded_signal = np.array([], dtype=np.float32)

    def save_wav(self):
        if len(self.recorded_signal) > 0:
            sf.write("output_dtmf.wav", self.recorded_signal, self.dtmf.fs)
            messagebox.showinfo("Başarılı", "Sinyal 'output_dtmf.wav' olarak kaydedildi.")

    def decode_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Ses Dosyası", "*.wav")])
        if file_path:
            signal, _ = sf.read(file_path)
            if len(signal.shape) > 1: signal = signal[:, 0]
            decoded = self.dtmf.decode_signal(signal)
            messagebox.showinfo("Sonuç", f"Çözülen Metin: {decoded}")

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()