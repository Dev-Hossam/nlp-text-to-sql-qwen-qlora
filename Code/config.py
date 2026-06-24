# ── Dataset Path ──
DATASET_PATH = r'/teamspace/studios/this_studio/text_to_sql.csv'

# ── Model ──
MODEL_ID    = 'Qwen/Qwen2.5-1.5B-Instruct'  
# config.py
RUN_NAME   = ''
OUTPUT_DIR = (
    f'/teamspace/studios/this_studio/qwen25_1.5b_instruct_sql_qlora/{RUN_NAME}'
    if RUN_NAME else
    '/teamspace/studios/this_studio/qwen25_1.5b_instruct_sql_qlora'
)
# ── Sequence ──
MAX_SEQ_LEN = 512       

# ── Data ──
SAMPLE_SIZE   = 80_000
MIN_SQL_TOKENS = 3
TRAIN_RATIO   = 0.90
VAL_RATIO     = 0.05
TEST_RATIO    = 0.05

# ── LoRA ──
LORA_R        = 64       # 64 for 1.5B instruct
LORA_ALPHA    = 128      
LORA_DROPOUT  = 0.05

# ── Training ──
EPOCHS        = 2        
BATCH_SIZE    = 32       
GRAD_ACCUM    = 2        
LEARNING_RATE = 1.5e-4   
WARMUP_RATIO  = 0.05     
WEIGHT_DECAY  = 0.01
LR_SCHEDULER  = 'cosine'

# ── Speed ──
NUM_WORKERS   = 80       
PREFETCH      = 4        

# ── Evaluation ──
EVAL_SAMPLES  = 100
EVAL_STEPS    = 250      # How often to run eval during training
SAVE_STEPS    = 250      # How often to save checkpoints

# ── Random Seed ──
SEED = 42

# ── System Prompt ──
SYSTEM_PROMPT = (
    "You are an expert SQL assistant. "
    "Given a natural language question and optional database schema, "
    "generate a correct and efficient SQL query. "
    "Output only the SQL query, nothing else."
)