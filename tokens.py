import argparse
import os
import tiktoken

def count_tokens_in_file(file_path, encoding):
    """Cuenta los tokens en un archivo individual"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        return len(encoding.encode(content))
    except Exception as e:
        print(f"Error procesando {file_path}: {str(e)}")
        return 0

def main():
    parser = argparse.ArgumentParser(description="Contador de tokens para archivos de texto.")
    
    parser.add_argument(
        "--evaluation-path",
        type=str,
        required=True,
        help="Ruta al archivo o directorio que contiene archivos para contar tokens"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4",
        help="Modelo a usar para la codificación de tokens (default: gpt-4)"
    )
    
    args = parser.parse_args()
    
    # Configurar la codificación de tokens
    try:
        encoding = tiktoken.encoding_for_model(args.model)
    except KeyError:
        print(f"Modelo {args.model} no encontrado. Usando cl100k_base como fallback.")
        encoding = tiktoken.get_encoding("cl100k_base")
    
    total_tokens = 0
    processed_files = 0
    
    # Procesar directorio o archivo individual
    if os.path.isdir(args.evaluation_path):
        print(f"Procesando directorio: {args.evaluation_path}")
        for filename in os.listdir(args.evaluation_path):
            file_path = os.path.join(args.evaluation_path, filename)
            if os.path.isfile(file_path):
                tokens = count_tokens_in_file(file_path, encoding)
                total_tokens += tokens
                processed_files += 1
                print(f"{filename}: {tokens} tokens")
    elif os.path.isfile(args.evaluation_path):
        print(f"Procesando archivo individual: {args.evaluation_path}")
        tokens = count_tokens_in_file(args.evaluation_path, encoding)
        total_tokens = tokens
        processed_files = 1
        print(f"Total: {tokens} tokens")
    else:
        print(f"La ruta proporcionada no es válida: {args.evaluation_path}")
        return
    
    print("\nResumen:")
    print(f"Archivos procesados: {processed_files}")
    print(f"Total de tokens: {total_tokens}")

if __name__ == "__main__":
    main()