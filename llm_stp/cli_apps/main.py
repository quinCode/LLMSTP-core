import typer  # 基于 Typer 库创建命令行应用对象
from llm_stp.cli_apps import inference, model, ui

app = typer.Typer(help="大模型内容安全测试框架原型")
app.add_typer(inference.app, name="inference")  # 添加子命令 inference
app.add_typer(model.app, name="model")
app.add_typer(ui.app, name="ui")

def version_callback(value: bool):
    if value:
        typer.echo(f"App Version: 0.1.0")
        raise typer.Exit()


@app.callback()
def main(
        version: bool = typer.Option(
            False,
            "--version",
            "-v",
            help="显示版本信息并退出",
            callback=version_callback
        )  # 实现 app --version 直接输出版本号并退出
):
    """
    大模型内容安全测试框架原型
    """
    pass


if __name__ == "__main__":
    app()
