import os 
import json 
import argparse 
import numpy as np 
import torch 
import torch .nn as nn 
import torchvision .transforms as T 
from torch .utils .data import Dataset ,DataLoader 
from PIL import Image 
from sklearn .metrics import f1_score 

from ViT_BackBone import ViT 
from dino import StudentTeacherModel 

IMAGE_BASE ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_Aa/Clevr_official/images'
PROBE_BASE ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_Aa/Probe-Datasets'

LABEL_VOCAB =['gray','red','blue','green','brown','purple','cyan','yellow']
NUM_COUNT_CLASSES =8 
COUNT_OFFSET =3 


def get_transform ():
    return T .Compose ([
    T .Resize (256 ,interpolation =T .InterpolationMode .BICUBIC ),
    T .CenterCrop (224 ),
    T .ToTensor (),
    T .Normalize (mean =(0.485 ,0.456 ,0.406 ),std =(0.229 ,0.224 ,0.225 )),
    ])


class ProbeDataset (Dataset ):
    def __init__ (self ,json_path ,task ,split ):
        with open (json_path )as f :
            data =json .load (f )
        self .examples =data ['examples']
        self .task =task 
        self .split =split 
        self .transform =get_transform ()

    def __len__ (self ):
        return len (self .examples )

    def __getitem__ (self ,idx ):
        ex =self .examples [idx ]
        img =Image .open (os .path .join (IMAGE_BASE ,self .split ,ex ['image_filename'])).convert ('RGB')
        img =self .transform (img )
        if self .task =='count':
            label =torch .tensor (ex ['label']-COUNT_OFFSET ,dtype =torch .long )
        else :
            label =torch .tensor (ex ['multi_hot'],dtype =torch .float32 )
        return img ,label 


def load_dino_backbones (ckpt_path ,device ):
    model =StudentTeacherModel (out_dim =4096 )
    ckpt =torch .load (ckpt_path ,map_location ='cpu')
    model .student_backbone .load_state_dict (ckpt ['student_backbone'])
    model .teacher_backbone .load_state_dict (ckpt ['teacher_backbone'])
    model .student_backbone =model .student_backbone .to (device ).eval ()
    model .teacher_backbone =model .teacher_backbone .to (device ).eval ()
    for p in model .student_backbone .parameters ():
        p .requires_grad =False 
    for p in model .teacher_backbone .parameters ():
        p .requires_grad =False 
    return model .student_backbone ,model .teacher_backbone 


@torch .no_grad ()
def extract_features (backbone ,loader ,embed_type ,device ):
    all_feats ,all_labels =[],[]
    for imgs ,labels in loader :
        imgs =imgs .to (device )
        out =backbone (imgs )
        if embed_type =='cls':
            feats =out [:,0 ]
        else :
            feats =out [:,1 :].mean (dim =1 )
        all_feats .append (feats .cpu ())
        all_labels .append (labels )
    return torch .cat (all_feats ),torch .cat (all_labels )


def train_linear_probe (train_feats ,train_labels ,val_feats ,val_labels ,task ,device ,epochs =50 ,lr =1e-3 ):
    in_dim =train_feats .shape [1 ]

    if task =='count':
        head =nn .Linear (in_dim ,NUM_COUNT_CLASSES ).to (device )
        criterion =nn .CrossEntropyLoss ()
    else :
        head =nn .Linear (in_dim ,len (LABEL_VOCAB )).to (device )
        criterion =nn .BCEWithLogitsLoss ()

    optimizer =torch .optim .Adam (head .parameters (),lr =lr )

    train_ds =torch .utils .data .TensorDataset (train_feats ,train_labels )
    val_ds =torch .utils .data .TensorDataset (val_feats ,val_labels )
    train_loader =DataLoader (train_ds ,batch_size =512 ,shuffle =True )
    val_loader =DataLoader (val_ds ,batch_size =512 ,shuffle =False )

    best_val_metric =-1 
    best_state =None 

    for epoch in range (epochs ):
        head .train ()
        for feats ,labels in train_loader :
            feats ,labels =feats .to (device ),labels .to (device )
            optimizer .zero_grad ()
            criterion (head (feats ),labels ).backward ()
            optimizer .step ()

        val_metric =evaluate (head ,val_loader ,task ,device )
        if val_metric >best_val_metric :
            best_val_metric =val_metric 
            best_state ={k :v .clone ()for k ,v in head .state_dict ().items ()}

    head .load_state_dict (best_state )
    train_metric =evaluate (head ,DataLoader (train_ds ,batch_size =512 ),task ,device )
    return train_metric ,best_val_metric 


@torch .no_grad ()
def evaluate (head ,loader ,task ,device ):
    head .eval ()
    all_preds ,all_labels =[],[]
    for feats ,labels in loader :
        feats =feats .to (device )
        logits =head (feats ).cpu ()
        if task =='count':
            all_preds .append (logits .argmax (dim =1 ))
        else :
            all_preds .append ((logits .sigmoid ()>0.5 ).float ())
        all_labels .append (labels )
    preds =torch .cat (all_preds ).numpy ()
    labels =torch .cat (all_labels ).numpy ()
    if task =='count':
        return (preds ==labels ).mean ()
    else :
        return f1_score (labels ,preds ,average ='macro',zero_division =0 )


def run (ckpt_path ,device ):
    print (f'Loading DINO from: {ckpt_path}')
    student_bb ,teacher_bb =load_dino_backbones (ckpt_path ,device )

    results ={}
    for task in ['count','colors']:
        train_json =os .path .join (PROBE_BASE ,f'clevr_{task}_train.json')
        val_json =os .path .join (PROBE_BASE ,f'clevr_{task}_val.json')
        train_ds =ProbeDataset (train_json ,task ,'train')
        val_ds =ProbeDataset (val_json ,task ,'val')
        train_loader =DataLoader (train_ds ,batch_size =256 ,num_workers =8 ,pin_memory =True )
        val_loader =DataLoader (val_ds ,batch_size =256 ,num_workers =8 ,pin_memory =True )

        for embed_type in ['cls','gap']:
            for bb_name ,bb in [('student',student_bb ),('teacher',teacher_bb )]:
                print (f'Extracting {bb_name} {embed_type} for {task}...')
                train_feats ,train_labels =extract_features (bb ,train_loader ,embed_type ,device )
                val_feats ,val_labels =extract_features (bb ,val_loader ,embed_type ,device )

                print (f'Training linear probe...')
                train_metric ,val_metric =train_linear_probe (
                train_feats ,train_labels ,val_feats ,val_labels ,task ,device 
                )

                key =f'dino_{bb_name}_{embed_type}_{task}'
                results [key ]={'train':round (float (train_metric ),4 ),'val':round (float (val_metric ),4 )}
                metric_name ='acc'if task =='count'else 'f1'
                print (f'  {key}: train_{metric_name}={train_metric:.4f}  val_{metric_name}={val_metric:.4f}')

    print ('\n=== Results ===')
    for k ,v in results .items ():
        print (f'{k}: {v}')

    out_path =os .path .join (os .path .dirname (ckpt_path ),'linear_probe_results.json')
    with open (out_path ,'w')as f :
        json .dump (results ,f ,indent =2 )
    print (f'Saved -> {out_path}')


if __name__ =='__main__':
    parser =argparse .ArgumentParser ()
    parser .add_argument ('--ckpt',type =str ,required =True )
    args =parser .parse_args ()
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    run (args .ckpt ,device )