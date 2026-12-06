import os 
import json 
import argparse 
import numpy as np 
import torch 
import torchvision .transforms as T 
from torch .utils .data import Dataset ,DataLoader 
from PIL import Image 
from sklearn .manifold import TSNE 
import matplotlib .pyplot as plt 
import matplotlib .cm as cm 

from dino import StudentTeacherModel 

IMAGE_BASE ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_Aa/Clevr_official/images/train'
PROBE_JSON ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_Aa/Probe-Datasets/clevr_count_train.json'


def get_transform ():
    return T .Compose ([
    T .Resize (256 ,interpolation =T .InterpolationMode .BICUBIC ),
    T .CenterCrop (224 ),
    T .ToTensor (),
    T .Normalize (mean =(0.485 ,0.456 ,0.406 ),std =(0.229 ,0.224 ,0.225 )),
    ])


class ImageDataset (Dataset ):
    def __init__ (self ,examples ):
        self .examples =examples 
        self .transform =get_transform ()

    def __len__ (self ):
        return len (self .examples )

    def __getitem__ (self ,idx ):
        ex =self .examples [idx ]
        img =Image .open (os .path .join (IMAGE_BASE ,ex ['image_filename'])).convert ('RGB')
        return self .transform (img ),ex ['label']


def load_dino_backbones (ckpt_path ,device ):
    model =StudentTeacherModel (out_dim =4096 )
    ckpt =torch .load (ckpt_path ,map_location ='cpu')
    model .student_backbone .load_state_dict (ckpt ['student_backbone'])
    model .teacher_backbone .load_state_dict (ckpt ['teacher_backbone'])
    student =model .student_backbone .to (device ).eval ()
    teacher =model .teacher_backbone .to (device ).eval ()
    for p in list (student .parameters ())+list (teacher .parameters ()):
        p .requires_grad =False 
    return student ,teacher 


@torch .no_grad ()
def extract_cls (backbone ,loader ,device ):
    feats ,labels =[],[]
    for imgs ,lbls in loader :
        out =backbone (imgs .to (device ))
        feats .append (out [:,0 ].cpu ().numpy ())
        labels .append (lbls .numpy ())
    return np .concatenate (feats ),np .concatenate (labels )


def plot_tsne (embeddings_2d ,labels ,title ,out_path ):
    counts =sorted (set (labels ))
    cmap =cm .get_cmap ('tab10',len (counts ))
    fig ,ax =plt .subplots (figsize =(10 ,8 ))
    for i ,c in enumerate (counts ):
        mask =labels ==c 
        ax .scatter (embeddings_2d [mask ,0 ],embeddings_2d [mask ,1 ],
        s =2 ,alpha =0.4 ,color =cmap (i ),label =str (c ))
    ax .legend (title ='Object Count',markerscale =4 ,loc ='best')
    ax .set_title (title )
    ax .set_xticks ([])
    ax .set_yticks ([])
    plt .tight_layout ()
    plt .savefig (out_path ,dpi =150 )
    plt .close ()
    print (f'Saved -> {out_path}')


def run (ckpt_path ,n_samples =70000 ,out_dir =None ):
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    if out_dir is None :
        out_dir =os .path .dirname (ckpt_path )
    os .makedirs (out_dir ,exist_ok =True )

    with open (PROBE_JSON )as f :
        all_examples =json .load (f )['examples']
    examples =all_examples [:n_samples ]

    loader =DataLoader (
    ImageDataset (examples ),batch_size =256 ,
    num_workers =8 ,pin_memory =True ,shuffle =False 
    )

    print (f'Loading DINO from: {ckpt_path}')
    student ,teacher =load_dino_backbones (ckpt_path ,device )

    for name ,bb in [('student',student ),('teacher',teacher )]:
        print (f'Extracting {name} CLS features for {len(examples)} images...')
        feats ,labels =extract_cls (bb ,loader ,device )

        print (f'Running t-SNE...')
        tsne =TSNE (n_components =2 ,perplexity =50 ,max_iter =1000 ,random_state =42 ,verbose =1 )
        emb_2d =tsne .fit_transform (feats )

        out_path =os .path .join (out_dir ,f'tsne_dino_{name}.png')
        plot_tsne (emb_2d ,labels ,f'DINO {name.capitalize()} — t-SNE (colored by object count)',out_path )

    print ('Done.')


if __name__ =='__main__':
    parser =argparse .ArgumentParser ()
    parser .add_argument ('--ckpt',type =str ,required =True )
    parser .add_argument ('--n_samples',type =int ,default =70000 )
    parser .add_argument ('--out_dir',type =str ,default =None )
    args =parser .parse_args ()
    run (args .ckpt ,args .n_samples ,args .out_dir )