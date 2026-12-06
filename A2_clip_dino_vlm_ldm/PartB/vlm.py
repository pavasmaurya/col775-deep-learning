import os 
import re 
import sys 
import json 
import math 
import argparse 
from collections import Counter 

import torch 
import torch .nn as nn 
from torch .utils .data import Dataset ,DataLoader 
from PIL import Image 
import torchvision .transforms as T 
from tqdm import tqdm 

from ViT_BackBone import ViT 


CLEVR_BASE ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/my_local_dataset_folder/A2_dataset/Part_Aa/Clevr_official'
LLM_NAME ='/scratch/ee/btech/ee3230385/ASSIGNMENT_2/models/Qwen3-4B-Instruct-2507'
DINO_DIM =384 


def scene_to_caption (scene ):
    objs =scene ['objects']
    n =len (objs )
    counts =Counter (f"{o['size']} {o['color']} {o['material']} {o['shape']}"for o in objs )
    parts =[f"{cnt} {desc}"for desc ,cnt in counts .items ()]
    return f"An image with {n} objects: {', '.join(parts)}"


def load_dino_student (ckpt_path ):
    ckpt =torch .load (ckpt_path ,map_location ='cpu')
    vit =ViT (embed_dim =DINO_DIM ,patch_size =16 ,image_size =224 )
    state ={k .replace ('module.',''):v for k ,v in ckpt ['student_backbone'].items ()}
    vit .load_state_dict (state )
    return vit 


def clean_generated (text ):
    text =re .sub (r'<think>.*?</think>','',text ,flags =re .DOTALL )
    return text .strip ()


def corpus_bleu (hypotheses ,references ):
    n_gram_matches =[0 ]*4 
    n_gram_totals =[0 ]*4 
    hyp_len =0 
    ref_len =0 
    for hyp ,ref in zip (hypotheses ,references ):
        h =hyp .split ()
        r =ref .split ()
        hyp_len +=len (h )
        ref_len +=len (r )
        for n in range (1 ,5 ):
            h_ngrams =Counter (tuple (h [i :i +n ])for i in range (max (0 ,len (h )-n +1 )))
            r_ngrams =Counter (tuple (r [i :i +n ])for i in range (max (0 ,len (r )-n +1 )))
            n_gram_matches [n -1 ]+=sum ((h_ngrams &r_ngrams ).values ())
            n_gram_totals [n -1 ]+=max (0 ,len (h )-n +1 )
    if hyp_len ==0 or any (m ==0 for m in n_gram_matches ):
        return 0.0 
    bp =1.0 if hyp_len >=ref_len else math .exp (1.0 -ref_len /hyp_len )
    log_bleu =sum (math .log (m /t )for m ,t in zip (n_gram_matches ,n_gram_totals ))/4 
    return bp *math .exp (log_bleu )*100 


IMAGE_TRANSFORM =T .Compose ([
T .Resize (256 ),
T .CenterCrop (224 ),
T .ToTensor (),
T .Normalize (mean =[0.485 ,0.456 ,0.406 ],std =[0.229 ,0.224 ,0.225 ]),
])


class CaptioningDataset (Dataset ):
    def __init__ (self ,split ,max_samples =None ):
        with open (f'{CLEVR_BASE}/scenes/CLEVR_{split}_scenes.json')as f :
            scenes =json .load (f )['scenes']
        if max_samples :
            scenes =scenes [:max_samples ]
        self .img_dir =f'{CLEVR_BASE}/images/{split}'
        self .items =[(s ['image_filename'],scene_to_caption (s ))for s in scenes ]

    def __len__ (self ):
        return len (self .items )

    def __getitem__ (self ,idx ):
        fname ,caption =self .items [idx ]
        img =Image .open (os .path .join (self .img_dir ,fname )).convert ('RGB')
        return IMAGE_TRANSFORM (img ),caption 


class QADataset (Dataset ):
    def __init__ (self ,split ,max_samples =None ):
        with open (f'{CLEVR_BASE}/questions/CLEVR_{split}_questions.json')as f :
            questions =json .load (f )['questions']
        if max_samples :
            questions =questions [:max_samples ]
        self .img_dir =f'{CLEVR_BASE}/images/{split}'
        self .items =[
        (q ['image_filename'],q ['question'],str (q ['answer']),q .get ('factual_explanation',''))
        for q in questions 
        ]

    def __len__ (self ):
        return len (self .items )

    def __getitem__ (self ,idx ):
        fname ,question ,answer ,explanation =self .items [idx ]
        img =Image .open (os .path .join (self .img_dir ,fname )).convert ('RGB')
        return IMAGE_TRANSFORM (img ),question ,answer ,explanation 


class MLPProjector (nn .Module ):
    def __init__ (self ,vit_dim ,llm_dim ):
        super ().__init__ ()
        self .net =nn .Sequential (
        nn .Linear (vit_dim ,llm_dim ),
        nn .GELU (),
        nn .Linear (llm_dim ,llm_dim ),
        )

    def forward (self ,x ):
        return self .net (x )


class VLM (nn .Module ):
    def __init__ (self ,dino_ckpt ,llm_name =LLM_NAME ):
        super ().__init__ ()
        from transformers import AutoTokenizer ,AutoModelForCausalLM 

        self .dino_ckpt =dino_ckpt 
        self .llm_name =llm_name 

        self .vision_encoder =load_dino_student (dino_ckpt )
        for p in self .vision_encoder .parameters ():
            p .requires_grad =False 
        self .vision_encoder .eval ()

        self .tokenizer =AutoTokenizer .from_pretrained (llm_name ,trust_remote_code =True )
        if self .tokenizer .pad_token is None :
            self .tokenizer .pad_token =self .tokenizer .eos_token 
        self .tokenizer .padding_side ='right'

        self .llm =AutoModelForCausalLM .from_pretrained (
        llm_name ,torch_dtype =torch .bfloat16 ,trust_remote_code =True 
        )
        self .projector =MLPProjector (DINO_DIM ,self .llm .config .hidden_size )

    def freeze_llm (self ):
        for p in self .llm .parameters ():
            p .requires_grad =False 

    def encode_images (self ,images ):
        with torch .no_grad ():
            patch =self .vision_encoder .get_patch_tokens (images .float ())
        llm_dtype =next (self .llm .parameters ()).dtype 
        return self .projector (patch ).to (llm_dtype )

    def _build_inputs (self ,images ,prompts ,completions ,device ):
        tok =self .tokenizer 
        B =images .shape [0 ]
        vis =self .encode_images (images )
        N =vis .shape [1 ]
        llm_dtype =vis .dtype 

        p_enc =tok (prompts ,return_tensors ='pt',padding ='longest',
        truncation =True ,max_length =256 ,add_special_tokens =True ).to (device )
        c_enc =tok (completions ,return_tensors ='pt',padding ='longest',
        truncation =True ,max_length =256 ,add_special_tokens =False ).to (device )

        embed =self .llm .get_input_embeddings ()
        p_emb =embed (p_enc .input_ids ).to (llm_dtype )
        c_emb =embed (c_enc .input_ids ).to (llm_dtype )

        inputs_embeds =torch .cat ([vis ,p_emb ,c_emb ],dim =1 )

        attn_mask =torch .cat ([
        torch .ones (B ,N ,dtype =torch .long ,device =device ),
        p_enc .attention_mask ,
        c_enc .attention_mask ,
        ],dim =1 )

        img_lbl =torch .full ((B ,N ),-100 ,device =device ,dtype =torch .long )
        p_lbl =torch .full_like (p_enc .input_ids ,-100 )
        c_lbl =c_enc .input_ids .masked_fill (c_enc .attention_mask ==0 ,-100 )
        labels =torch .cat ([img_lbl ,p_lbl ,c_lbl ],dim =1 )

        return inputs_embeds ,attn_mask ,labels 

    def forward (self ,images ,prompts ,completions ,device ):
        inputs_embeds ,attn_mask ,labels =self ._build_inputs (images ,prompts ,completions ,device )
        return self .llm (inputs_embeds =inputs_embeds ,attention_mask =attn_mask ,labels =labels )

    @torch .no_grad ()
    def generate_text (self ,images ,prompts ,device ,max_new_tokens =64 ):
        tok =self .tokenizer 
        B =images .shape [0 ]
        vis =self .encode_images (images )
        N =vis .shape [1 ]
        llm_dtype =vis .dtype 

        enc =tok (prompts ,return_tensors ='pt',padding ='longest',
        truncation =True ,max_length =256 ,add_special_tokens =True ).to (device )
        p_emb =self .llm .get_input_embeddings ()(enc .input_ids ).to (llm_dtype )

        inputs_embeds =torch .cat ([vis ,p_emb ],dim =1 )
        attn_mask =torch .cat ([
        torch .ones (B ,N ,dtype =torch .long ,device =device ),
        enc .attention_mask ,
        ],dim =1 )

        out_ids =self .llm .generate (
        inputs_embeds =inputs_embeds ,
        attention_mask =attn_mask ,
        max_new_tokens =max_new_tokens ,
        do_sample =False ,
        pad_token_id =tok .pad_token_id ,
        eos_token_id =tok .eos_token_id ,
        )
        decoded =tok .batch_decode (out_ids ,skip_special_tokens =True )
        return [clean_generated (t )for t in decoded ]


def evaluate_captioning (model ,dataset ,device ,batch_size ,max_eval =5000 ):
    subset =torch .utils .data .Subset (dataset ,range (min (max_eval ,len (dataset ))))
    loader =DataLoader (subset ,batch_size =batch_size ,shuffle =False ,
    num_workers =4 ,pin_memory =True )
    model .eval ()
    hyps ,refs =[],[]
    exact =0 
    for images ,captions in tqdm (loader ,desc ='Eval captioning',leave =False ):
        images =images .to (device )
        prompts =['Describe this image.\n']*images .shape [0 ]
        preds =model .generate_text (images ,prompts ,device ,max_new_tokens =128 )
        for pred ,ref in zip (preds ,captions ):
            hyps .append (pred )
            refs .append (ref )
            exact +=int (pred .strip ().lower ()==ref .strip ().lower ())
    bleu =corpus_bleu (hyps ,refs )
    exact_acc =exact /len (refs )
    return bleu ,exact_acc 


def evaluate_qa (model ,dataset ,device ,batch_size ,max_eval =5000 ):
    subset =torch .utils .data .Subset (dataset ,range (min (max_eval ,len (dataset ))))

    def collate (batch ):
        imgs =torch .stack ([b [0 ]for b in batch ])
        return imgs ,[b [1 ]for b in batch ],[b [2 ]for b in batch ],[b [3 ]for b in batch ]

    loader =DataLoader (subset ,batch_size =batch_size ,shuffle =False ,
    num_workers =4 ,pin_memory =True ,collate_fn =collate )
    model .eval ()
    exact =0 
    total =0 
    for images ,questions ,answers ,_ in tqdm (loader ,desc ='Eval QA',leave =False ):
        images =images .to (device )
        prompts =[f"Question: {q}\nAnswer:"for q in questions ]
        preds =model .generate_text (images ,prompts ,device ,max_new_tokens =32 )
        for pred ,ans in zip (preds ,answers ):
            pred_clean =pred .strip ().lower ()
            ans_clean =ans .strip ().lower ()
            exact +=int (pred_clean ==ans_clean )
            total +=1 
    return exact /total if total >0 else 0.0 


def train_stage1 (args ):
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    os .makedirs (args .out_dir ,exist_ok =True )

    model =VLM (args .dino_ckpt )
    model .freeze_llm ()
    model .llm .gradient_checkpointing_enable ()
    model .to (device )

    optimizer =torch .optim .AdamW (
    model .projector .parameters (),lr =args .lr ,weight_decay =0.01 
    )
    scheduler =torch .optim .lr_scheduler .CosineAnnealingLR (
    optimizer ,T_max =args .epochs 
    )

    start_epoch =1 
    stats =[]
    existing =[
    f for f in os .listdir (args .out_dir )
    if f .startswith ('stage1_epoch_')and f .endswith ('.pth')
    ]
    if existing :
        latest =max (int (f [len ('stage1_epoch_'):-len ('.pth')])for f in existing )
        resume_path =os .path .join (args .out_dir ,f'stage1_epoch_{latest}.pth')
        ckpt =torch .load (resume_path ,map_location ='cpu')
        model .projector .load_state_dict (ckpt ['projector'])
        if 'optimizer'in ckpt :
            optimizer .load_state_dict (ckpt ['optimizer'])
        if 'scheduler'in ckpt :
            scheduler .load_state_dict (ckpt ['scheduler'])
        start_epoch =latest +1 
        results_path =os .path .join (args .out_dir ,'stage1_results.json')
        if os .path .exists (results_path ):
            with open (results_path )as f :
                stats =json .load (f )
        print (f'Resumed from epoch {latest}, starting epoch {start_epoch}')

    train_ds =CaptioningDataset ('train')
    val_ds =CaptioningDataset ('val')

    def collate_cap (batch ):
        imgs =torch .stack ([b [0 ]for b in batch ])
        return imgs ,[b [1 ]for b in batch ]

    train_loader =DataLoader (
    train_ds ,batch_size =args .batch_size ,shuffle =True ,
    num_workers =8 ,pin_memory =True ,collate_fn =collate_cap ,
    persistent_workers =True ,
    )

    for epoch in range (start_epoch ,args .epochs +1 ):
        model .projector .train ()
        model .llm .eval ()
        model .vision_encoder .eval ()

        total_loss =0.0 
        optimizer .zero_grad ()
        for step ,(images ,captions )in enumerate (tqdm (train_loader ,desc =f'S1 Ep{epoch}')):
            images =images .to (device )
            prompts =['Describe this image.\n']*images .shape [0 ]
            out =model (images ,prompts ,captions ,device )
            loss =out .loss /args .grad_accum 
            loss .backward ()
            total_loss +=out .loss .item ()

            if (step +1 )%args .grad_accum ==0 :
                nn .utils .clip_grad_norm_ (model .projector .parameters (),1.0 )
                optimizer .step ()
                optimizer .zero_grad ()

            if args .max_steps is not None and (step +1 )>=args .max_steps :
                break 

        scheduler .step ()
        avg_loss =total_loss /len (train_loader )

        torch .save ({
        'epoch':epoch ,
        'projector':model .projector .state_dict (),
        'optimizer':optimizer .state_dict (),
        'scheduler':scheduler .state_dict (),
        'dino_ckpt':args .dino_ckpt ,
        'llm_name':model .llm_name ,
        },os .path .join (args .out_dir ,f'stage1_epoch_{epoch}.pth'))

        train_bleu ,train_exact =evaluate_captioning (
        model ,CaptioningDataset ('train'),device ,args .batch_size ,max_eval =args .max_eval 
        )
        val_bleu ,val_exact =evaluate_captioning (model ,val_ds ,device ,args .batch_size ,max_eval =args .max_eval )

        print (f'Epoch {epoch}: loss={avg_loss:.4f} | '
        f'train bleu={train_bleu:.2f} exact={train_exact:.4f} | '
        f'val bleu={val_bleu:.2f} exact={val_exact:.4f}')

        stats .append ({
        'epoch':epoch ,'loss':avg_loss ,
        'train_bleu':train_bleu ,'train_exact':train_exact ,
        'val_bleu':val_bleu ,'val_exact':val_exact ,
        })
        with open (os .path .join (args .out_dir ,'stage1_results.json'),'w')as f :
            json .dump (stats ,f ,indent =2 )

    torch .save ({
    'epoch':args .epochs ,
    'projector':model .projector .state_dict (),
    'dino_ckpt':args .dino_ckpt ,
    'llm_name':model .llm_name ,
    },os .path .join (args .out_dir ,'stage1_final.pth'))
    print ('Stage 1 done.')


def train_stage2 (args ):
    from peft import get_peft_model ,LoraConfig ,TaskType 

    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    os .makedirs (args .out_dir ,exist_ok =True )

    s1 =torch .load (os .path .join (args .stage1_dir ,'stage1_final.pth'),map_location ='cpu')
    model =VLM (s1 ['dino_ckpt'],s1 .get ('llm_name',LLM_NAME ))
    model .projector .load_state_dict (s1 ['projector'])

    lora_cfg =LoraConfig (
    task_type =TaskType .CAUSAL_LM ,
    r =16 ,
    lora_alpha =32 ,
    target_modules =['q_proj','k_proj','v_proj','o_proj'],
    lora_dropout =0.05 ,
    bias ='none',
    )
    model .llm =get_peft_model (model .llm ,lora_cfg )
    model .llm .print_trainable_parameters ()
    model .llm .enable_input_require_grads ()
    model .llm .gradient_checkpointing_enable ()

    model .to (device )

    trainable =[p for p in model .projector .parameters ()]+[p for p in model .llm .parameters ()if p .requires_grad ]
    optimizer =torch .optim .AdamW (trainable ,lr =args .lr ,weight_decay =0.01 )
    scheduler =torch .optim .lr_scheduler .CosineAnnealingLR (
    optimizer ,T_max =args .epochs 
    )

    start_epoch =1 
    stats =[]
    existing =[
    f for f in os .listdir (args .out_dir )
    if f .startswith ('stage2_epoch_')and f .endswith ('.pth')
    ]
    if existing :
        latest =max (int (f [len ('stage2_epoch_'):-len ('.pth')])for f in existing )
        resume_path =os .path .join (args .out_dir ,f'stage2_epoch_{latest}.pth')
        ckpt =torch .load (resume_path ,map_location ='cpu')
        model .projector .load_state_dict (ckpt ['projector'])
        model .llm .load_state_dict (ckpt ['lora'],strict =False )
        if 'optimizer'in ckpt :
            optimizer .load_state_dict (ckpt ['optimizer'])
        if 'scheduler'in ckpt :
            scheduler .load_state_dict (ckpt ['scheduler'])
        start_epoch =latest +1 
        results_path =os .path .join (args .out_dir ,'stage2_results.json')
        if os .path .exists (results_path ):
            with open (results_path )as f :
                stats =json .load (f )
        print (f'Resumed from epoch {latest}, starting epoch {start_epoch}')

    train_ds =QADataset ('train',max_samples =args .max_samples )
    val_ds =QADataset ('val')

    def collate_qa (batch ):
        imgs =torch .stack ([b [0 ]for b in batch ])
        return imgs ,[b [1 ]for b in batch ],[b [2 ]for b in batch ],[b [3 ]for b in batch ]

    train_loader =DataLoader (
    train_ds ,batch_size =args .batch_size ,shuffle =True ,
    num_workers =8 ,pin_memory =True ,collate_fn =collate_qa ,
    persistent_workers =True ,
    )

    for epoch in range (start_epoch ,args .epochs +1 ):
        model .projector .train ()
        model .llm .train ()
        model .vision_encoder .eval ()

        total_loss =0.0 
        optimizer .zero_grad ()
        for step ,(images ,questions ,answers ,explanations )in enumerate (
        tqdm (train_loader ,desc =f'S2 Ep{epoch}')):
            images =images .to (device )
            prompts =[f"Question: {q}\nAnswer:"for q in questions ]
            completions =[]
            for ans ,exp in zip (answers ,explanations ):
                if exp :
                    completions .append (f" {exp}\nAnswer: {ans}")
                else :
                    completions .append (f" {ans}")

            out =model (images ,prompts ,completions ,device )
            loss =out .loss /args .grad_accum 
            loss .backward ()
            total_loss +=out .loss .item ()

            if (step +1 )%args .grad_accum ==0 :
                nn .utils .clip_grad_norm_ (trainable ,1.0 )
                optimizer .step ()
                optimizer .zero_grad ()

        scheduler .step ()
        avg_loss =total_loss /len (train_loader )

        model .llm .save_pretrained (os .path .join (args .out_dir ,f'stage2_epoch_{epoch}_lora'))
        torch .save ({
        'epoch':epoch ,
        'projector':model .projector .state_dict (),
        'lora':{k :v for k ,v in model .llm .state_dict ().items ()if 'lora_'in k },
        'optimizer':optimizer .state_dict (),
        'scheduler':scheduler .state_dict (),
        'dino_ckpt':s1 ['dino_ckpt'],
        'llm_name':s1 .get ('llm_name',LLM_NAME ),
        },os .path .join (args .out_dir ,f'stage2_epoch_{epoch}.pth'))

        train_exact =evaluate_qa (model ,QADataset ('train',max_samples =5000 ),device ,args .batch_size )
        val_exact =evaluate_qa (model ,val_ds ,device ,args .batch_size )

        print (f'Epoch {epoch}: loss={avg_loss:.4f} | '
        f'train exact={train_exact:.4f} | val exact={val_exact:.4f}')

        stats .append ({
        'epoch':epoch ,'loss':avg_loss ,
        'train_exact':train_exact ,'val_exact':val_exact ,
        })
        with open (os .path .join (args .out_dir ,'stage2_results.json'),'w')as f :
            json .dump (stats ,f ,indent =2 )

    model .llm .save_pretrained (os .path .join (args .out_dir ,'stage2_final_lora'))
    torch .save ({
    'epoch':args .epochs ,
    'projector':model .projector .state_dict (),
    'dino_ckpt':s1 ['dino_ckpt'],
    'llm_name':s1 .get ('llm_name',LLM_NAME ),
    },os .path .join (args .out_dir ,'stage2_final.pth'))
    print ('Stage 2 done.')


def main ():
    parser =argparse .ArgumentParser ()
    sub =parser .add_subparsers (dest ='stage')

    s1 =sub .add_parser ('stage1')
    s1 .add_argument ('--dino_ckpt',required =True )
    s1 .add_argument ('--out_dir',required =True )
    s1 .add_argument ('--epochs',type =int ,default =10 )
    s1 .add_argument ('--batch_size',type =int ,default =4 )
    s1 .add_argument ('--lr',type =float ,default =1e-4 )
    s1 .add_argument ('--grad_accum',type =int ,default =16 )
    s1 .add_argument ('--max_steps',type =int ,default =None )
    s1 .add_argument ('--max_eval',type =int ,default =5000 )

    s2 =sub .add_parser ('stage2')
    s2 .add_argument ('--stage1_dir',required =True )
    s2 .add_argument ('--out_dir',required =True )
    s2 .add_argument ('--epochs',type =int ,default =5 )
    s2 .add_argument ('--batch_size',type =int ,default =4 )
    s2 .add_argument ('--lr',type =float ,default =2e-5 )
    s2 .add_argument ('--grad_accum',type =int ,default =8 )
    s2 .add_argument ('--max_samples',type =int ,default =None )

    args =parser .parse_args ()
    if args .stage =='stage1':
        train_stage1 (args )
    elif args .stage =='stage2':
        train_stage2 (args )
    else :
        parser .print_help ()


if __name__ =='__main__':
    main ()