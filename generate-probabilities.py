import argparse
import glob
import os
import random
import time
import numpy as np
from openai.error import RateLimitError, APIError
from src.probabilities import calculate_probabilities
from src.metrics import calculate_metrics
from src.llm import execute_llm

def generate_random_parameters():
    """Genera alpha's con 3 decimales que suman exactamente 1 y beta's en (0,1)"""
    # Generamos 3 valores aleatorios entre 0 y 1000 (para trabajar con enteros)
    rand_ints = sorted([random.randint(0, 1000) for _ in range(3)])
    
    # Calculamos los 4 alpha's como enteros que suman 1000
    alpha_1 = rand_ints[0]
    alpha_2 = rand_ints[1] - rand_ints[0]
    alpha_3 = rand_ints[2] - rand_ints[1]
    alpha_4 = 1000 - rand_ints[2]
    
    # Convertimos a valores entre 0 y 1 con exactamente 3 decimales
    alphas = [x / 1000 for x in [alpha_1, alpha_2, alpha_3, alpha_4]]
    
    # Generamos beta's con exactamente 3 decimales en (0,1)
    betas = [round(random.uniform(0.001, 0.999), 3) for _ in range(4)]
    
    # Formateamos con exactamente 3 decimales
    params_str = (
        f"alpha_1={alphas[0]:.3f}\n"
        f"alpha_2={alphas[1]:.3f}\n"
        f"alpha_3={alphas[2]:.3f}\n"
        f"alpha_4={alphas[3]:.3f}\n"
        f"beta_1={betas[0]:.3f}\n"
        f"beta_2={betas[1]:.3f}\n"
        f"beta_3={betas[2]:.3f}\n"
        f"beta_4={betas[3]:.3f}"
    )
    
    return params_str, alphas, betas

def process_single_file(eval_file, prompt_file, api_key, provider, model, llm_output_dir, max_retries=5, random_mode=False):
    retry_count = 0
    while retry_count < max_retries:
        try:
            metrics = calculate_metrics(eval_file)
            
            if random_mode:
                # Modo aleatorio: generar parámetros aleatorios
                params_str, alphas, betas = generate_random_parameters()
                
                # Guardar la salida simulada del LLM
                llm_output_file = os.path.join(llm_output_dir, os.path.basename(eval_file))
                with open(llm_output_file, 'w', encoding='utf-8') as f:
                    f.write(params_str)
                
                # Calcular probabilidades con parámetros aleatorios
                calculate_probabilities(metrics, params_str, eval_file)
            else:
                # Modo normal: usar el LLM real
                start_time = time.time()  # Iniciar cronómetro
                
                output_llm = execute_llm(
                    prompt_file=prompt_file,
                    api_key=api_key,
                    provider=provider,
                    model=model
                )
                
                end_time = time.time()  # Detener cronómetro
                elapsed_time = end_time - start_time
                
                # Guardar la salida del LLM
                llm_output_file = os.path.join(llm_output_dir, os.path.basename(eval_file))
                with open(llm_output_file, 'w', encoding='utf-8') as f:
                    f.write(output_llm)
                
                # Registrar el tiempo de respuesta
                time_file = os.path.join(llm_output_dir, "response_times.csv")
                file_exists = os.path.exists(time_file)
                
                with open(time_file, 'a', encoding='utf-8') as f:
                    if not file_exists:
                        f.write("filename,response_time\n")
                    f.write(f"{os.path.basename(eval_file)},{elapsed_time:.3f}\n")
                
                calculate_probabilities(metrics, output_llm, eval_file)
            
            return True  # Éxito
            
        except RateLimitError as e:
            retry_count += 1
            wait_time = min(2 ** retry_count, 60)  # Backoff exponencial (max 60s)
            print(f"Rate limit exceeded. Waiting {wait_time} seconds before retry {retry_count}/{max_retries}")
            time.sleep(wait_time)
            
        except APIError as e:
            print(f"API Error: {e}")
            return False  # Error no recuperable
            
        except Exception as e:
            print(f"Unexpected error processing {os.path.basename(eval_file)}: {e}")
            return False  # Error no recuperable
    
    print(f"Failed to process {os.path.basename(eval_file)} after {max_retries} retries")
    return False

def main():
    parser = argparse.ArgumentParser(description="Batch processing for OptiPattern.")
    
    parser.add_argument("--evaluation-dir", type=str, required=True,
                      help="Directory containing evaluation graph files")
    parser.add_argument("--prompt-dir", type=str, required=True,
                      help="Directory containing prompt files")
    parser.add_argument("--probabilities-dir", type=str, default="outputs/probabilities",
                      help="Directory to store probability outputs")
    parser.add_argument("--llm-output-dir", type=str, default="outputs/llm_output",
                      help="Directory to store LLM outputs")
    parser.add_argument("--api-key", type=str, required=True,
                      help="LLM API key")
    parser.add_argument("--provider", type=str, default="anthropic",
                      help="Provider: anthropic or openai (default: anthropic)")
    parser.add_argument("--model", type=str, default="claude-3-opus-20240229",
                      help="Model name (default: claude-3-opus-20240229)")
    parser.add_argument("--batch-size", type=int, default=30,
                      help="Files per batch (default: 30)")
    parser.add_argument("--batch-delay", type=int, default=120,
                      help="Seconds between batches (default: 120)")
    parser.add_argument("--force", action="store_true",
                      help="Force reprocessing even if output exists")
    parser.add_argument("--random-mode", action="store_true",
                      help="Use random alpha and beta values instead of LLM output")
    
    args = parser.parse_args()

    # Crear directorios si no existen
    os.makedirs(args.probabilities_dir, exist_ok=True)
    os.makedirs(args.llm_output_dir, exist_ok=True)

    # Obtener lista de archivos ya procesados
    existing_prob_files = set(glob.glob(os.path.join(args.probabilities_dir, "*.txt")))
    
    # Obtener lista de archivos de evaluación
    eval_files = sorted(glob.glob(os.path.join(args.evaluation_dir, "*.txt")))
    total_files = len(eval_files)
    processed_files = 0
    skipped_files = 0

    print(f"\nStarting processing of {total_files} files...")
    print(f"Existing probability files: {len(existing_prob_files)}")
    print(f"Force reprocessing: {'Yes' if args.force else 'No'}")
    print(f"Random mode: {'Yes' if args.random_mode else 'No'}\n")

    # Procesar en lotes
    for i in range(0, total_files, args.batch_size):
        batch = eval_files[i:i + args.batch_size]
        print(f"\nProcessing batch {i//args.batch_size + 1}: {len(batch)} files")
        batch_processed = 0
        
        for eval_file in batch:
            base_name = os.path.basename(eval_file)
            prompt_file = os.path.join(args.prompt_dir, base_name)
            prob_file = os.path.join(args.probabilities_dir, base_name)
            
            # Verificar si ya existe el archivo de probabilidades
            if not args.force and prob_file in existing_prob_files:
                print(f"Skipping {base_name} (already processed)")
                skipped_files += 1
                continue
                
            if os.path.exists(prompt_file) or args.random_mode:
                print(f"Processing {base_name}...")
                success = process_single_file(eval_file, prompt_file, args.api_key, 
                                           args.provider, args.model, args.llm_output_dir,
                                           random_mode=args.random_mode)
                if success:
                    processed_files += 1
                    batch_processed += 1
                    existing_prob_files.add(prob_file)  # Agregar a los procesados
            else:
                print(f"Skipping {base_name} (no matching prompt)")
                skipped_files += 1
        
        # Esperar entre lotes si no es el último y se procesaron archivos
        if batch_processed > 0 and i + args.batch_size < total_files:
            print(f"Batch completed. Waiting {args.batch_delay} seconds...")
            time.sleep(args.batch_delay)
    
    print(f"\nProcessing complete:")
    print(f"- Total files: {total_files}")
    print(f"- Processed: {processed_files}")
    print(f"- Skipped (already processed): {skipped_files - (total_files - processed_files - len(existing_prob_files))}")
    print(f"- Skipped (no prompt): {total_files - processed_files - len(existing_prob_files)}")

if __name__ == "__main__":
    main()