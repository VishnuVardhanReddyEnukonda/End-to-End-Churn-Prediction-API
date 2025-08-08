# Step 1: Start with an official Python base image
FROM python:3.11-slim

# Step 2: Set the working directory inside the container
WORKDIR /app

# Step 3: Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout=600 -r requirements.txt

# Step 4: Copy the rest of the application code into the container
COPY . .

# Step 5: Expose the port the app runs on
EXPOSE 8000

# Step 6: Define the command to run the application
# Use 0.0.0.0 to make it accessible from outside the container
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]