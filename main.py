import argparse
from pathlib import Path
from src.config import Config
from src.pipeline import Pipeline

def main():
    p = argparse.ArgumentParser(description='Prompted football player tracking and segmentation')
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('outputs/result.mp4'))
    p.add_argument('--tracker',choices=['csrt','kcf'],default='csrt')
    p.add_argument('--weights',default='sam_b.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--history',type=int,default=90)
    p.add_argument('--roi',type=int,nargs=4,metavar=('X','Y','W','H'))
    p.add_argument('--show',action='store_true')
    args = vars(p.parse_args())
    if args['roi'] is not None:
        args['roi'] = tuple(args['roi'])
    print(Pipeline(Config(**args)).run())

if __name__ == '__main__':
    main()
