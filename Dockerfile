FROM python:3.10-slim

# تحديد المجلد داخل السيرفر
WORKDIR /code

# نسخ ملف المكتبات وتثبيتها
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# نسخ باقي ملفات المشروع ومجلد الـ DB
COPY . .

# Hugging Face Spaces تحتاج لتشغيل السيرفر على بورت 7860 تحديداً
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
