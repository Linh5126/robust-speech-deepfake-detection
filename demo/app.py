import argparse
import os
from pathlib import Path
import shutil
import sys
import torch
from src.model_registry import load_models


def main():
    p=argparse.ArgumentParser(description='CS431 AASIST local demo')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--port',type=int,default=7860)
    p.add_argument('--allow-partial',action='store_true',help='Cho phép thử khi chưa đủ 4 checkpoint')
    p.add_argument('--check',action='store_true',help='Kiểm tra checkpoint rồi thoát')
    p.add_argument('--threads',type=int,default=min(4,os.cpu_count() or 1))
    a=p.parse_args()
    if a.threads<1: p.error('--threads phải >= 1')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available(): p.error('CUDA không khả dụng. Dùng --device cpu hoặc cài PyTorch CUDA phù hợp.')
    torch.set_num_threads(a.threads)
    try:
        models,records,missing=load_models(device,a.allow_partial)
    except (OSError,ValueError,RuntimeError,TypeError) as e:
        print(f'Lỗi nạp mô hình: {e}',file=sys.stderr); return 1
    print('Device:',device,'| FFmpeg:',shutil.which('ffmpeg') or 'NOT FOUND')
    for row in records: print(row['Mô hình'], '| epoch:',row['Epoch'],'| seed:',row['Seed'],'| Dev threshold:',row['Ngưỡng Dev'])
    if missing: print('CHẾ ĐỘ MỘT PHẦN: thiếu',', '.join(missing))
    if a.check: return 0
    os.environ['GRADIO_ANALYTICS_ENABLED']='False'
    from src.ui import build_ui
    app=build_ui(models,records,missing,device,Path(__file__).resolve().parent/'samples')
    app.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',server_port=a.port,share=False,show_error=True,inbrowser=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
