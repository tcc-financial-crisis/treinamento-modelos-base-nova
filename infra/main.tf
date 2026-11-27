# Lambda de treino — imagem de container no ECR.
#
# Mesmo bucket do ETL: crisis-tcc-data-<conta>. Quem dispara é a Lambda do ETL
# (invocação assíncrona, TRAIN_FUNCTION) ou o console/CLI, à mão.

data "aws_caller_identity" "current" {}

data "aws_iam_role" "lab" {
  name = "LabRole"
}

locals {
  bucket = "${var.project}-data-${data.aws_caller_identity.current.account_id}"
}

resource "aws_cloudwatch_log_group" "treino" {
  name              = "/aws/lambda/${var.project}-treino"
  retention_in_days = 14
}

resource "aws_lambda_function" "treino" {
  function_name = "${var.project}-treino"
  role          = data.aws_iam_role.lab.arn
  package_type  = "Image"
  image_uri     = var.image_uri
  timeout       = var.lambda_timeout
  memory_size   = var.lambda_memory

  environment {
    variables = {
      DATA_BUCKET = local.bucket
      DATASET_KEY = "processed/dataset_v2.csv"
      OUT_DIR     = "/tmp/treino"
      HORIZON     = var.horizon
    }
  }

  depends_on = [aws_cloudwatch_log_group.treino]
}
