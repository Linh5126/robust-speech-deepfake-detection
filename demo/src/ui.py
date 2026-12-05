import gradio as gr
import pandas as pd
import shutil
from pathlib import Path
from .inference_app import SR
from .service import analyze, export_csv
from .visualization import plot_comparison
from .transformations import CONDITIONS


def build_ui(models, records, missing, device, samples_root):
    choices={'-- Tự tải audio / thu âm --': None}
    samples_root=Path(samples_root)
    for label in ('bonafide','spoof'):
        for p in sorted((samples_root/label).glob('*')):
            if p.suffix.lower() in ('.flac','.wav','.mp3','.ogg','.m4a'):
                choices[f'{label} / {p.name}']=str(p.resolve())
    def choose(name):
        return choices.get(name)
    def predict(path,condition):
        if not path: raise gr.Error('Hãy chọn audio hoặc thu âm trước.')
        try:
            x,y,table=analyze(path,condition,models,device)
            info=f'{len(x)/SR:.2f} s • 16 kHz mono • 1 crop 64.600 mẫu (4,04 s đầu; audio ngắn được lặp) • {device.upper()} • seed biến đổi 1234.'
            return table,(SR,y),plot_comparison(x,y),info,export_csv(table,condition,device)
        except Exception as e:
            raise gr.Error(str(e)) from e
    with gr.Blocks(title='CS431 | AASIST – Speech Deepfake Detection') as app:
        gr.Markdown('# Phát hiện giọng nói giả\nAASIST · Nghiên cứu độ bền trước biến đổi âm thanh')
        status=f'**{len(models)} mô hình đã nạp · {device.upper()}**'
        if missing: status+=' · Chế độ kiểm tra một phần (thiếu '+', '.join(missing)+')'
        if not shutil.which('ffmpeg'): status+=' · Chưa có FFmpeg: các biến đổi MP3/Opus không chạy được.'
        gr.Markdown(status)
        with gr.Row():
            with gr.Column(scale=3):
                sample=gr.Dropdown(list(choices),value=next(iter(choices)),label='Mẫu có nhãn (nếu đã tải)')
                audio=gr.Audio(sources=['upload','microphone'],type='filepath',format=None,label='Audio gốc')
            with gr.Column(scale=2):
                cond=gr.Dropdown(CONDITIONS,value='Gốc',label='Biến đổi âm thanh')
                go=gr.Button('Phân tích',variant='primary')
                reset=gr.Button('Xóa kết quả')
                info=gr.Textbox(label='Thông tin xử lý',interactive=False)
        result=gr.Dataframe(label='So sánh kết quả trước và sau biến đổi',interactive=False,wrap=True)
        with gr.Row():
            playback=gr.Audio(label='Audio sau biến đổi',interactive=False)
            csv=gr.File(label='Xuất kết quả CSV',interactive=False)
        plot=gr.Plot(label='Dạng sóng và Log-Mel (tối đa 15 giây đầu)')
        with gr.Accordion('Thông tin checkpoint và ngưỡng Dev',open=False):
            gr.Dataframe(value=pd.DataFrame(records),interactive=False,wrap=True)
        gr.Markdown('**Cách đọc:** Score = logit spoof − logit bonafide; score ≥ ngưỡng Dev thì dự đoán giả. Score không phải xác suất. Seed 2026 chưa có ngưỡng full Dev nên chỉ hiển thị score. Các biến đổi là mô phỏng minh họa, không phải kiểm thử Zalo/Messenger. Đồ thị Log-Mel không phải đặc trưng đầu vào của AASIST. Không dùng hệ thống làm bằng chứng xác thực tuyệt đối.')
        sample.change(choose,inputs=sample,outputs=audio)
        go.click(predict,[audio,cond],[result,playback,plot,info,csv],concurrency_limit=1)
        reset.click(lambda:(next(iter(choices)),None,'Gốc',None,None,None,'',None),outputs=[sample,audio,cond,result,playback,plot,info,csv])
    return app
