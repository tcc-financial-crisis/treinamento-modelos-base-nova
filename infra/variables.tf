variable "aws_region" {
  description = "Região AWS."
  type        = string
  default     = "us-east-1"
}

variable "project" {
  description = "Prefixo de nomes. Precisa ser igual ao do ETL (crisis-tcc)."
  type        = string
  default     = "crisis-tcc"
}

variable "image_uri" {
  description = "URI da imagem no ECR (saída do ./build.sh)."
  type        = string
}

variable "lambda_memory" {
  description = "Memória da Lambda de treino em MB."
  type        = number
  default     = 2048
}

variable "lambda_timeout" {
  description = "Timeout da Lambda de treino em segundos (máx. 900)."
  type        = number
  default     = 900
}

variable "horizon" {
  description = "Horizonte do alvo em meses (3, 6 ou 12)."
  type        = number
  default     = 12
}
