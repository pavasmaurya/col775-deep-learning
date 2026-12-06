import os 
import json 
import math 
import copy 
import argparse 
import numpy as np 
import torch 
import torch .nn as nn 
import torch .nn .functional as F 
import torchvision .transforms as T 
from torch .utils .data import Dataset ,DataLoader 
from PIL import Image 

from ViT_BackBone import ViT 


class DINOHead (nn .Module ):
    def __init__ (self ,in_dim =384 ,out_dim =4096 ,hidden_dim =2048 ,bottleneck_dim =256 ):
        super ().__init__ ()
        self .mlp =nn .Sequential (
        nn .Linear (in_dim ,hidden_dim ),
        nn .GELU (),
        nn .Linear (hidden_dim ,hidden_dim ),
        nn .GELU (),
        nn .Linear (hidden_dim ,bottleneck_dim ),
        )
        self .last_layer =nn .utils .weight_norm (nn .Linear (bottleneck_dim ,out_dim ,bias =False ))
        self .last_layer .weight_g .data .fill_ (1 )
        self .last_layer .weight_g .requires_grad =False 

    def forward (self ,x ):
        x =self .mlp (x )
        x =F .normalize (x ,dim =-1 ,p =2 )
        x =self .last_layer (x )
        return x 


class StudentTeacherModel (nn .Module ):
    def __init__ (self ,out_dim =4096 ):
        super ().__init__ ()
        self .student_backbone =ViT (embed_dim =384 ,patch_size =16 ,image_size =224 )
        self .student_head =DINOHead (in_dim =384 ,out_dim =out_dim )
        self .teacher_backbone =ViT (embed_dim =384 ,patch_size =16 ,image_size =224 )
        self .teacher_head =DINOHead (in_dim =384 ,out_dim =out_dim )
        self .teacher_backbone .load_state_dict (self .student_backbone .state_dict ())
        self .teacher_head .load_state_dict (self .student_head .state_dict ())

        for p in self .teacher_backbone .parameters ():
            p .requires_grad =False 
        for p in self .teacher_head .parameters ():
            p .requires_grad =False 

    def forward (self ,global_cat ,local_cat ):
        with torch .no_grad ():
            t_out =self .teacher_head (self .teacher_backbone .get_cls_token (global_cat ))
        s_global =self .student_head (self .student_backbone .get_cls_token (global_cat ))
        s_local =self .student_head (self .student_backbone .get_cls_token (local_cat ))
        return s_global ,s_local ,t_out 

    @torch .no_grad ()
    def update_teacher (self ,momentum ):
        for ps ,pt in zip (self .student_backbone .parameters (),self .teacher_backbone .parameters ()):
            pt .data =momentum *pt .data +(1 -momentum )*ps .data 
        for ps ,pt in zip (self .student_head .parameters (),self .teacher_head .parameters ()):
            pt .data =momentum *pt .data +(1 -momentum )*ps .data 


class CLEVRImageDataset (Dataset ):
    def __init__ (self ,image_dir ,global_transform ,local_transform ,n_local_crops =8 ):
        self .image_dir =image_dir 
        self .images =sorted (f for f in os .listdir (image_dir )
        if f .endswith ('.png')or f .endswith ('.jpg'))
        self .global_transform =global_transform 
        self .local_transform =local_transform 
        self .n_local_crops =n_local_crops 

    def __len__ (self ):
        return len (self .images )

    def __getitem__ (self ,idx ):
        img =Image .open (os .path .join (self .image_dir ,self .images [idx ])).convert ('RGB')
        views =[self .global_transform (img ),self .global_transform (img )]
        views +=[self .local_transform (img )for _ in range (self .n_local_crops )]
        return views 


def collate_views (batch ):
    n_views =len (batch [0 ])
    return [torch .stack ([item [v ]for item in batch ])for v in range (n_views )]


def get_transforms ():
    mean =(0.485 ,0.456 ,0.406 )
    std =(0.229 ,0.224 ,0.225 )

    global_transform =T .Compose ([
    T .RandomResizedCrop (224 ,scale =(0.4 ,1.0 ),interpolation =T .InterpolationMode .BICUBIC ),
    T .RandomHorizontalFlip (),
    T .ColorJitter (brightness =0.4 ,contrast =0.4 ,saturation =0.2 ,hue =0.1 ),
    T .RandomGrayscale (p =0.2 ),
    T .GaussianBlur (kernel_size =23 ,sigma =(0.1 ,2.0 )),
    T .ToTensor (),
    T .Normalize (mean =mean ,std =std ),
    ])

    local_transform =T .Compose ([
    T .RandomResizedCrop (96 ,scale =(0.05 ,0.4 ),interpolation =T .InterpolationMode .BICUBIC ),
    T .RandomHorizontalFlip (),
    T .ColorJitter (brightness =0.4 ,contrast =0.4 ,saturation =0.2 ,hue =0.1 ),
    T .RandomGrayscale (p =0.2 ),
    T .RandomApply ([T .GaussianBlur (kernel_size =9 ,sigma =(0.1 ,2.0 ))],p =0.5 ),
    T .ToTensor (),
    T .Normalize (mean =mean ,std =std ),
    ])

    return global_transform ,local_transform 


class DINOLoss (nn .Module ):
    def __init__ (self ,out_dim =4096 ,student_temp =0.1 ,teacher_temp =0.04 ,center_momentum =0.9 ):
        super ().__init__ ()
        self .student_temp =student_temp 
        self .teacher_temp =teacher_temp 
        self .center_momentum =center_momentum 
        self .register_buffer ('center',torch .zeros (1 ,out_dim ))

    def forward (self ,student_outputs ,teacher_outputs ):
        teacher_probs =[
        F .softmax ((t -self .center )/self .teacher_temp ,dim =-1 ).detach ()
        for t in teacher_outputs 
        ]
        student_log_probs =[
        F .log_softmax (s /self .student_temp ,dim =-1 )
        for s in student_outputs 
        ]

        loss =0.0 
        n_pairs =0 
        for i ,t_prob in enumerate (teacher_probs ):
            for j ,s_log_prob in enumerate (student_log_probs ):
                if i ==j :
                    continue 
                loss +=-torch .sum (t_prob *s_log_prob ,dim =-1 ).mean ()
                n_pairs +=1 

        loss /=n_pairs 
        self ._update_center (teacher_outputs )
        return loss 

    @torch .no_grad ()
    def _update_center (self ,teacher_outputs ):
        batch_center =torch .cat (teacher_outputs ,dim =0 ).float ().mean (dim =0 ,keepdim =True )
        self .center =self .center *self .center_momentum +batch_center *(1 -self .center_momentum )


def cosine_schedule (base ,final ,n_iters ,warmup_iters =0 ,warmup_start =0.0 ):
    schedule =[]
    if warmup_iters >0 :
        schedule =list (np .linspace (warmup_start ,base ,warmup_iters ))
    iters =np .arange (n_iters -warmup_iters )
    schedule +=list (final +0.5 *(base -final )*(1 +np .cos (np .pi *iters /max (len (iters ),1 ))))
    return np .array (schedule )


def make_run_dir (base ,lr ,weight_decay ,batch_size ,out_dim ,epochs ):
    run_name =f'lr{lr}_wd{weight_decay}_bs{batch_size}_dim{out_dim}_ep{epochs}'
    run_dir =os .path .join (base ,'checkpoints','dino',run_name )
    os .makedirs (run_dir ,exist_ok =True )
    return run_dir 


def train_dino (
data_dir ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_A/train/images',
checkpoint_base ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2',
out_dim =4096 ,
n_local_crops =8 ,
epochs =100 ,
batch_size =64 ,
lr =5e-4 ,
weight_decay =0.04 ,
wd_end =0.4 ,
momentum_base =0.996 ,
momentum_end =1.0 ,
warmup_epochs =10 ,
student_temp =0.1 ,
teacher_temp_start =0.04 ,
teacher_temp_end =0.07 ,
teacher_temp_warmup_epochs =30 ,
center_momentum =0.9 ,
num_workers =8 ,
resume =None ,
):
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    torch .backends .cudnn .benchmark =True 
    run_dir =make_run_dir (checkpoint_base ,lr ,weight_decay ,batch_size ,out_dim ,epochs )
    print (f'Device: {device}')
    print (f'Checkpoints: {run_dir}')

    global_tf ,local_tf =get_transforms ()
    dataset =CLEVRImageDataset (data_dir ,global_tf ,local_tf ,n_local_crops =n_local_crops )
    loader =DataLoader (dataset ,batch_size =batch_size ,shuffle =True ,
    num_workers =num_workers ,pin_memory =True ,
    collate_fn =collate_views ,drop_last =True ,
    persistent_workers =True )

    n_iters =epochs *len (loader )
    warmup_iters =warmup_epochs *len (loader )
    tt_warmup =teacher_temp_warmup_epochs *len (loader )

    model =StudentTeacherModel (out_dim =out_dim ).to (device )
    dino_loss =DINOLoss (out_dim =out_dim ,student_temp =student_temp ,
    teacher_temp =teacher_temp_start ,
    center_momentum =center_momentum ).to (device )

    if torch .cuda .device_count ()>1 :
        print (f'Using {torch.cuda.device_count()} GPUs')
        model =nn .DataParallel (model )

    raw_model =model .module if isinstance (model ,nn .DataParallel )else model 

    optimizer =torch .optim .AdamW (
    list (raw_model .student_backbone .parameters ())+list (raw_model .student_head .parameters ()),
    lr =lr ,weight_decay =weight_decay ,betas =(0.9 ,0.98 ),eps =1e-6 ,
    )

    lr_schedule =cosine_schedule (lr ,1e-6 ,n_iters ,warmup_iters =warmup_iters ,warmup_start =0.0 )
    wd_schedule =cosine_schedule (weight_decay ,wd_end ,n_iters )
    mom_schedule =cosine_schedule (momentum_base ,momentum_end ,n_iters )
    tt_schedule =np .concatenate ([
    np .linspace (teacher_temp_start ,teacher_temp_end ,tt_warmup ),
    np .full (n_iters -tt_warmup ,teacher_temp_end ),
    ])

    config ={
    'out_dim':out_dim ,'n_local_crops':n_local_crops ,'epochs':epochs ,
    'batch_size':batch_size ,'lr':lr ,'weight_decay':weight_decay ,
    'wd_end':wd_end ,'momentum_base':momentum_base ,'momentum_end':momentum_end ,
    'warmup_epochs':warmup_epochs ,'student_temp':student_temp ,
    'teacher_temp_start':teacher_temp_start ,'teacher_temp_end':teacher_temp_end ,
    'teacher_temp_warmup_epochs':teacher_temp_warmup_epochs ,
    'center_momentum':center_momentum ,
    }
    with open (os .path .join (run_dir ,'config.json'),'w')as f :
        json .dump (config ,f ,indent =2 )

    scaler =torch .amp .GradScaler ('cuda')
    stats_path =os .path .join (run_dir ,'stats.json')
    stats =[]
    start_epoch =0 

    if resume and os .path .exists (resume ):
        ckpt =torch .load (resume ,map_location =device )
        raw_model .student_backbone .load_state_dict (ckpt ['student_backbone'])
        raw_model .student_head .load_state_dict (ckpt ['student_head'])
        raw_model .teacher_backbone .load_state_dict (ckpt ['teacher_backbone'])
        raw_model .teacher_head .load_state_dict (ckpt ['teacher_head'])
        optimizer .load_state_dict (ckpt ['optimizer'])
        dino_loss .center =ckpt ['center'].to (device )
        if 'scaler'in ckpt :
            scaler .load_state_dict (ckpt ['scaler'])
        start_epoch =ckpt ['epoch']
        stats =ckpt .get ('stats',[])
        print (f'Resumed from epoch {start_epoch}')

    n_global =2 
    n_all =n_global +n_local_crops 

    for epoch in range (start_epoch ,epochs ):
        raw_model .student_backbone .train ()
        raw_model .student_head .train ()
        epoch_loss =0.0 
        step =epoch *len (loader )

        for views in loader :
            for pg in optimizer .param_groups :
                pg ['lr']=lr_schedule [step ]
                pg ['weight_decay']=wd_schedule [step ]

            dino_loss .teacher_temp =tt_schedule [step ]
            momentum =mom_schedule [step ]

            views =[v .to (device ,non_blocking =True )for v in views ]
            global_views =views [:n_global ]
            local_views =views [n_global :]

            global_cat =torch .cat (global_views ,dim =0 )
            local_cat =torch .cat (local_views ,dim =0 )

            with torch .amp .autocast ('cuda'):
                s_global ,s_local ,t_out =model (global_cat ,local_cat )

            student_outputs =[s .float ()for s in list (s_global .chunk (n_global ))+list (s_local .chunk (n_local_crops ))]
            teacher_outputs =[t .float ()for t in list (t_out .chunk (n_global ))]

            loss =dino_loss (student_outputs ,teacher_outputs )

            optimizer .zero_grad ()
            scaler .scale (loss ).backward ()
            scaler .unscale_ (optimizer )
            nn .utils .clip_grad_norm_ (
            list (raw_model .student_backbone .parameters ())+list (raw_model .student_head .parameters ()),
            max_norm =3.0 ,
            )
            scaler .step (optimizer )
            scaler .update ()
            raw_model .update_teacher (momentum )

            epoch_loss +=loss .item ()
            step +=1 

        epoch_stats ={
        'epoch':epoch +1 ,
        'loss':epoch_loss /len (loader ),
        'lr':float (lr_schedule [step -1 ]),
        'weight_decay':float (wd_schedule [step -1 ]),
        'momentum':float (mom_schedule [step -1 ]),
        'teacher_temp':float (tt_schedule [step -1 ]),
        }
        stats .append (epoch_stats )

        with open (stats_path ,'w')as f :
            json .dump (stats ,f ,indent =2 )

        print (f'Epoch [{epoch+1}/{epochs}] loss: {epoch_stats["loss"]:.4f} '
        f'lr: {epoch_stats["lr"]:.2e}  momentum: {epoch_stats["momentum"]:.4f}')

        if (epoch +1 )%10 ==0 :
            ckpt_path =os .path .join (run_dir ,f'epoch_{epoch+1}.pth')
            torch .save ({
            'epoch':epoch +1 ,
            'student_backbone':raw_model .student_backbone .state_dict (),
            'student_head':raw_model .student_head .state_dict (),
            'teacher_backbone':raw_model .teacher_backbone .state_dict (),
            'teacher_head':raw_model .teacher_head .state_dict (),
            'optimizer':optimizer .state_dict (),
            'scaler':scaler .state_dict (),
            'center':dino_loss .center ,
            'stats':stats ,
            },ckpt_path )
            print (f'checkpoint saved -> {ckpt_path}')

    final_path =os .path .join (run_dir ,'final.pth')
    torch .save ({
    'epoch':epochs ,
    'student_backbone':raw_model .student_backbone .state_dict (),
    'student_head':raw_model .student_head .state_dict (),
    'teacher_backbone':raw_model .teacher_backbone .state_dict (),
    'teacher_head':raw_model .teacher_head .state_dict (),
    'optimizer':optimizer .state_dict (),
    'scaler':scaler .state_dict (),
    'center':dino_loss .center ,
    'stats':stats ,
    },final_path )
    print (f'Training complete. Saved -> {final_path}')
    return model 


if __name__ =='__main__':
    parser =argparse .ArgumentParser ()
    parser .add_argument ('--resume',type =str ,default =None )
    args =parser .parse_args ()
    train_dino (resume =args .resume )