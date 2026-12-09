from pathlib import Path
import subprocess,json,os,argparse,re
parser=argparse.ArgumentParser(description="Serial integration checks for the unified Demo; never restarts services or devices.")
parser.add_argument('--build',type=Path,required=True)
parser.add_argument('--model',type=Path,required=True)
parser.add_argument('--nms-build',type=Path)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[3]
args.model=(root/args.model).resolve()
if args.nms_build:args.nms_build=(root/args.nms_build).resolve()
if not args.model.is_file():parser.error('model missing; pass --model MODEL.onnx')
out=(root/args.output).resolve();out.mkdir(parents=True,exist_ok=False)
build=(root/args.build).resolve();checks=[]
nms_env=None
if args.nms_build:
 # Match libraries and assembler templates to the configured optional SDK build.
 cache=(args.nms_build/'CMakeCache.txt').read_text()
 sdk_entries=[line.split('=',1)[1] for line in cache.splitlines() if line.startswith('RppRT_DIR:PATH=')]
 if len(sdk_entries)!=1:parser.error('--nms-build requires a configured RppRT_DIR')
 sdk=Path(sdk_entries[0])
 if not (sdk/'lib/libRppRT.so').is_file() or not (sdk/'assembler').is_dir():parser.error('optional NMS SDK library/templates missing')
 nms_env=dict(os.environ,RPPRT_KERNEL_ROOT=str(sdk/'assembler'),LD_LIBRARY_PATH=str(sdk/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
base=[str(build/'bin/yolov8_demo'),'-m',str(args.model),'--loops','3','--warmup','0','--verify-results']
def run(name,args,expected=0,env=None):
 """Execute one verification case and record its command, status and captured output."""
 command=['timeout','75s',*map(str,args)]
 with (out/(name+'.log')).open('w') as log:r=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env)
 checks.append(dict(name=name,command=command,returncode=r.returncode,expected=expected,status='PASS' if r.returncode==expected else 'FAIL'));(out/'checks.json').write_text(json.dumps(checks,indent=2));print(name,r.returncode,flush=True)
 if r.returncode!=expected:
  text=(out/(name+'.log')).read_text(errors='replace');print(text[-3000:],flush=True)
  if r.returncode in (124,134,139,-6,-11) or re.search('Connection refused|queue.*(?:fault|exception)|illegal memory access',text,re.I):raise SystemExit('Stopped after timeout/device fault: '+name)
run('rgb-four-trace',base+['-i',root/'assets/test.jpg','--channels',4,'--trace-dir',out/'trace-multi','--output-dir',out/'rgb-four','--csv',out/'rgb-four-times.csv','--summary-csv',out/'rgb-four-summary.csv','--detections-output',out/'rgb-four-detections.csv'])
for mode in ['early','after']:
 run('i420-'+mode,base+['-i',root/'assets/test_0.yuv','--yuv-width',1280,'--yuv-height',720,'--rgb-d2h',mode,'--trace','off','--channels',2,'--output-dir',out/('i420-'+mode),'--rgb-output',out/(mode+'.chw'),'--detections-output',out/(mode+'-detections.csv')])
for c in range(2):assert (out/f'early.channel_{c}.chw').read_bytes()==(out/f'after.channel_{c}.chw').read_bytes()
assert (out/'early-detections.csv').read_bytes()==(out/'after-detections.csv').read_bytes()
run('i420-cpu-view',base+['-i',root/'assets/test_0.yuv','--yuv-width',1280,'--yuv-height',720,'--trace','off','-o',out/'cpu-view.jpg'])
# Build a padded fixture from the checked-in 720p frame without image-library dependencies.
raw=(root/'assets/test_0.yuv').read_bytes();plane=1280*720
padded=out/'padded.i420'
padded.write_bytes(raw[:plane]+bytes([16])*(1280*16)+raw[plane:plane*5//4]+bytes([128])*(640*8)+raw[plane*5//4:plane*3//2]+bytes([128])*(640*8))
run('i420-full-padded',base+['-i',padded,'--yuv-width',1280,'--yuv-height',720,'--yuv-storage-height',736,'--yuv-range','full','--rgb-d2h','early','--trace','off','-o',out/'padded-full.jpg'])
for mode,extra in [('separate',['--execution-mode','separate']),('linear',['--resize-mode','linear']),('opt',['--onnx-opt','on']),('letterbox',['--execution-mode','separate','--preprocess-backend','fused'])]:
 run(mode,base+['-i',root/'assets/test.jpg','--trace','off',*extra])
for name,flags in [('invalid-export',['--channels',2,'--export-ir-dir',out/'bad-ir']),('invalid-rgb',['--rgb-d2h','early']),('invalid-nms',['--nms','bad']),('invalid-output',['--channels',2,'-o',out/'bad.jpg'])]:
 run(name,base+['-i',root/'assets/test.jpg','--trace','off',*flags],expected=1)
bad=out/'invalid.onnx';bad.write_bytes(b'not-an-onnx-model')
worker_base=list(base);worker_base[2]=str(bad)
run('worker-error-cleanup',worker_base+['-i',root/'assets/test.jpg','--channels',2,'--trace-dir',out/'trace-error'],expected=1)
assert '[TRACE] saved=' in (out/'worker-error-cleanup.log').read_text()
run('output-error-cleanup',base+['-i',root/'assets/test.jpg','-o',out/'missing-parent/output.jpg','--trace-dir',out/'trace-output-error'],expected=1)
# Export with the compatibility preload; replay the unmodified generation directory.
run('export-ir',['bash',root/'scripts/export_fused_ir.sh',*base,'-i',root/'assets/test.jpg','--trace','off','--export-ir-dir',out/'graph-ir'])
generations=list((out/'graph-ir').glob('run_*/generation_*'));assert len(generations)==1,generations
run('replay-ir',[str(build/'bin/yolov8_graph_ir_demo'),'--ir-dir',generations[0],'--warmup',0,'--loops',3,'--verify','--output',out/'replay'])
# Restore the captured RGB Host branch and verify its output after relocation.
run('export-early-rgb',['bash',root/'scripts/export_fused_ir.sh',*base,'-i',root/'assets/test_0.yuv','--yuv-width',1280,'--yuv-height',720,'--rgb-d2h','early','--trace','off','--export-ir-dir',out/'early-rgb-ir'])
early=next((out/'early-rgb-ir').glob('run_*/generation_*'))
run('replay-early-rgb',[build/'bin/yolov8_graph_ir_demo','--ir-dir',early,'--rgb-d2h','early','--warmup',1,'--loops',3,'--verify','--output',out/'replay-early-rgb'])
assert (out/'replay-early-rgb/preprocess_rgb.bin').read_bytes()==(early/'rt_preprocess_rgb.bin').read_bytes()
run('early-on-plain-reject',[build/'bin/yolov8_graph_ir_demo','--ir-dir',generations[0],'--rgb-d2h','early'],expected=1)
run('after-on-early-reject',[build/'bin/yolov8_graph_ir_demo','--ir-dir',early,'--rgb-d2h','after'],expected=1)
# A new input must update the rebound Host RGB buffer, rather than retain its snapshot.
black=[]
for name,size,value in [('preprocess_y',1280*720,16),('preprocess_u',1280*720//4,128),('preprocess_v',1280*720//4,128)]:
 file=out/(name+'.bin');file.write_bytes(bytes([value])*size);black+=['--input',name+'='+str(file)]
run('replay-black-rgb',[build/'bin/yolov8_graph_ir_demo','--ir-dir',early,'--rgb-d2h','early','--warmup',1,'--loops',3,'--output',out/'replay-black-rgb',*black])
assert set((out/'replay-black-rgb/preprocess_rgb.bin').read_bytes())=={0}
assert (out/'replay-black-rgb/output_count.bin').read_bytes()==bytes(4)
if args.nms_build:
 env=nms_env
 for mode in ['classic','performance','balanced','accuracy']:
  run('nms-'+mode,[args.nms_build/'bin/yolov8_demo',*base[1:],'-i',root/'assets/test.jpg','--nms',mode,'--trace','off','--output-dir',out/('nms-'+mode),'--detections-output',out/('nms-'+mode+'.csv')],env=env)
 nms_base=list(base);nms_base[0]=str(args.nms_build/'bin/yolov8_demo')
 run('new-nms-export',['bash',root/'scripts/export_fused_ir.sh',*nms_base,'-i',root/'assets/test_0.yuv','--yuv-width',1280,'--yuv-height',720,'--rgb-d2h','early','--nms','balanced','--trace','off','--export-ir-dir',out/'new-nms-ir'],env=env)
 generation=next((out/'new-nms-ir').glob('run_*/generation_*'))
 run('replay-new-nms',[args.nms_build/'bin/yolov8_graph_ir_demo','--ir-dir',generation,'--warmup',0,'--loops',2,'--verify','--output',out/'replay-new-nms'])
failed=[c['name'] for c in checks if c['returncode']!=c['expected']]
if failed:raise SystemExit('FAILED CONSOLIDATED DEMO CHECKS: '+', '.join(failed))
print('ALL CONSOLIDATED DEMO CHECKS PASSED',flush=True)
