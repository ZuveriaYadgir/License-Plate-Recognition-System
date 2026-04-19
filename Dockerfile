# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Install system dependencies for OpenCV and YOLOv8
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install gunicorn

# Copy the current directory contents into the container at /app
COPY . .

# Expose port 5001 (or whatever port Render assigns)
EXPOSE 5001

# Run wsgi.py when the container launches
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "wsgi:app"]
