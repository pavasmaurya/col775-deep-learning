import os 
import json 
import argparse 
from cleanfid import fid 


def _load_partial (path ):
    if os .path .exists (path ):
        try :
            with open (path )as f :
                return json .load (f )
        except Exception :
            return {}
    return {}


def _save (path ,data ):
    tmp =path +'.tmp'
    with open (tmp ,'w')as f :
        json .dump (data ,f ,indent =2 )
    os .replace (tmp ,path )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ('--output_dir',type =str ,required =True ,
    help ='Per-CFG output dir (contains ldm_generations/)')
    parser .add_argument ('--real_dir',type =str ,default =None ,
    help ='Real images dir (defaults to <parent>/real_val_images)')
    parser .add_argument ('--vae_dir',type =str ,default =None ,
    help ='VAE recon dir (defaults to <parent>/vae_reconstructions)')
    parser .add_argument ('--guidance_scale',type =float ,default =2.0 )
    parser .add_argument ('--compute_vae_fid',action ='store_true',
    help ='Also compute VAE recon FID (CFG-independent; only needed once)')
    parser .add_argument ('--device',type =str ,default ='cpu',
    help ="cleanfid device. CPU avoids the K40m kernel-image issue.")
    args =parser .parse_args ()

    parent =os .path .dirname (os .path .abspath (args .output_dir ))
    real_dir =args .real_dir or os .path .join (parent ,'real_val_images')
    vae_dir =args .vae_dir or os .path .join (parent ,'vae_reconstructions')
    ldm_gen_dir =os .path .join (args .output_dir ,'ldm_generations')

    n_real =len (os .listdir (real_dir ))if os .path .isdir (real_dir )else 0 
    n_vae =len (os .listdir (vae_dir ))if os .path .isdir (vae_dir )else 0 
    n_ldm =len (os .listdir (ldm_gen_dir ))if os .path .isdir (ldm_gen_dir )else 0 
    print (f"real_dir={real_dir} ({n_real} pngs)",flush =True )
    print (f"vae_dir={vae_dir} ({n_vae} pngs)",flush =True )
    print (f"ldm_gen_dir={ldm_gen_dir} ({n_ldm} pngs)",flush =True )

    out_path =os .path .join (args .output_dir ,'fid_results.json')
    out =_load_partial (out_path )
    out .setdefault ('num_samples',n_real )
    out ['guidance_scale']=args .guidance_scale 

    if args .compute_vae_fid :
        if 'vae_recon_fid'in out :
            print (f"=== VAE FID already saved: {out['vae_recon_fid']:.4f} ===",flush =True )
        else :
            print ("=== Computing FID: VAE recon vs real ===",flush =True )
            vae_fid =fid .compute_fid (real_dir ,vae_dir ,device =args .device )
            print (f"VAE Reconstruction FID: {vae_fid:.4f}",flush =True )
            out ['vae_recon_fid']=vae_fid 
            _save (out_path ,out )

    if 'ldm_gen_fid'in out :
        print (f"=== LDM FID already saved: {out['ldm_gen_fid']:.4f} ===",flush =True )
    else :
        print ("=== Computing FID: LDM gen vs real ===",flush =True )
        ldm_fid =fid .compute_fid (real_dir ,ldm_gen_dir ,device =args .device )
        print (f"LDM Text-to-Image FID:  {ldm_fid:.4f}",flush =True )
        out ['ldm_gen_fid']=ldm_fid 
        _save (out_path ,out )

    print (f"Wrote {out_path}",flush =True )


if __name__ =="__main__":
    main ()