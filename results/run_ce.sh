for g in ce_text_head ce_text_base img_check_mse ce_img_scale ce_img_base ce_img_struct ce_text_struct; do
  ~/jax-metal/bin/python run_sweeps.py $g
done
echo ALL_CE_DONE
