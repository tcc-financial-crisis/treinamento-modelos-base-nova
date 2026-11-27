output "function_name" {
  value = aws_lambda_function.treino.function_name
}

output "invoke_command" {
  value = "aws lambda invoke --function-name ${aws_lambda_function.treino.function_name} --payload '{\"run_id\":\"demo\"}' /tmp/treino.json && cat /tmp/treino.json"
}

output "log_tail_command" {
  value = "aws logs tail /aws/lambda/${aws_lambda_function.treino.function_name} --follow --since 15m"
}
