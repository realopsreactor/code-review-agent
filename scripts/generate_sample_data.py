#!/usr/bin/env python3
"""
Generate sample code data for training the complexity model
Creates good and bad code examples for ML training
"""

import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_good_examples(output_dir: Path):
    """Create examples of good, clean code"""
    
    good_examples = {
        "simple_calculator.py": '''"""Simple calculator with clean functions."""

def add(a, b):
    """Add two numbers."""
    return a + b

def subtract(a, b):
    """Subtract b from a."""
    return a - b

def multiply(a, b):
    """Multiply two numbers."""
    return a * b

def divide(a, b):
    """Divide a by b, handling division by zero."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b
''',

        "string_utils.py": '''"""Clean string utility functions."""

def clean_text(text):
    """Clean and normalize text."""
    if not text:
        return ""
    return text.strip().lower()

def count_words(text):
    """Count words in text."""
    if not text:
        return 0
    return len(text.split())

def capitalize_words(text):
    """Capitalize first letter of each word."""
    if not text:
        return ""
    return " ".join(word.capitalize() for word in text.split())
''',

        "data_validator.py": '''"""Simple data validation utilities."""

def is_valid_email(email):
    """Check if email format is valid."""
    if not email or "@" not in email:
        return False
    return "." in email.split("@")[1]

def is_positive_number(value):
    """Check if value is a positive number."""
    try:
        return float(value) > 0
    except (ValueError, TypeError):
        return False

def validate_user_data(user_data):
    """Validate basic user data."""
    required_fields = ["name", "email"]
    
    for field in required_fields:
        if field not in user_data:
            return False, f"Missing required field: {field}"
    
    if not is_valid_email(user_data["email"]):
        return False, "Invalid email format"
    
    return True, "Valid"
''',

        "file_helper.py": '''"""Clean file operations helper."""

import os
from pathlib import Path

def read_text_file(file_path):
    """Read text file safely."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None

def write_text_file(file_path, content):
    """Write text to file safely."""
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
        return True
    except Exception as e:
        print(f"Error writing file: {e}")
        return False

def list_files_by_extension(directory, extension):
    """List files with specific extension."""
    try:
        return list(Path(directory).glob(f"*.{extension}"))
    except Exception:
        return []
''',

        "simple_class.py": '''"""Well-designed simple class."""

class User:
    """Represents a user with basic information."""
    
    def __init__(self, name, email):
        """Initialize user with name and email."""
        self.name = name
        self.email = email
        self.is_active = True
    
    def deactivate(self):
        """Deactivate the user."""
        self.is_active = False
    
    def activate(self):
        """Activate the user."""
        self.is_active = True
    
    def get_display_name(self):
        """Get formatted display name."""
        return f"{self.name} ({self.email})"
    
    def __str__(self):
        """String representation of user."""
        status = "Active" if self.is_active else "Inactive"
        return f"User: {self.name} - {status}"
''',
    }
    
    for filename, content in good_examples.items():
        file_path = output_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    logger.info(f"Created {len(good_examples)} good code examples")


def create_bad_examples(output_dir: Path):
    """Create examples of bad, complex code"""
    
    bad_examples = {
        "complex_mess.py": '''"""Overly complex and poorly structured code."""

def do_everything(data, config, options, settings, cache, logger, processor, validator, transformer, handler):
    """Function that tries to do everything - anti-pattern."""
    if data:
        if config:
            if options:
                if settings:
                    if settings.get('enabled'):
                        if data.get('type') == 'complex':
                            if config.get('process_complex', False):
                                results = []
                                for item in data.get('items', []):
                                    if item:
                                        if item.get('active'):
                                            if item.get('priority', 0) > settings.get('min_priority', 0):
                                                for sub_item in item.get('sub_items', []):
                                                    if sub_item:
                                                        if sub_item.get('valid'):
                                                            if validator and validator.validate(sub_item):
                                                                if transformer:
                                                                    transformed = transformer.transform(sub_item)
                                                                    if transformed:
                                                                        if processor:
                                                                            processed = processor.process(transformed)
                                                                            if processed:
                                                                                if handler:
                                                                                    handled = handler.handle(processed)
                                                                                    if handled:
                                                                                        results.append(handled)
                                                                                    else:
                                                                                        logger.error("Handler failed")
                                                                                else:
                                                                                    logger.error("No handler")
                                                                            else:
                                                                                logger.error("Processor failed")
                                                                        else:
                                                                            logger.error("No processor")
                                                                    else:
                                                                        logger.error("Transformer failed")
                                                                else:
                                                                    logger.error("No transformer")
                                                            else:
                                                                logger.error("Validation failed")
                                                        else:
                                                            logger.error("Sub-item invalid")
                                                    else:
                                                        logger.error("No sub-item")
                                            else:
                                                logger.error("Priority too low")
                                        else:
                                            logger.error("Item not active")
                                    else:
                                        logger.error("No item")
                                return results
                            else:
                                logger.error("Complex processing disabled")
                        else:
                            logger.error("Wrong data type")
                    else:
                        logger.error("Settings disabled")
                else:
                    logger.error("No settings")
            else:
                logger.error("No options")
        else:
            logger.error("No config")
    else:
        logger.error("No data")
    return None
''',

        "god_class.py": '''"""God class anti-pattern - does too many things."""

class SystemManager:
    """Class that manages everything - anti-pattern."""
    
    def __init__(self):
        self.users = {}
        self.files = {}
        self.database = None
        self.cache = {}
        self.logger = None
        self.config = {}
        self.processors = {}
        self.validators = {}
        self.transformers = {}
        self.handlers = {}
        self.monitors = {}
        self.alerts = {}
        self.reports = {}
        self.backups = {}
        self.security = {}
    
    def manage_user_creation_with_validation_and_file_handling_and_database_operations(self, user_data, file_data, options):
        """Method that does way too many things."""
        # User validation
        if not user_data:
            self.log_error("No user data")
            return False
        
        # File handling
        if file_data:
            for file_info in file_data:
                if file_info.get('type') == 'image':
                    if file_info.get('size', 0) > self.config.get('max_file_size', 1000000):
                        self.log_error("File too large")
                        return False
                    
                    # Process image
                    for processor_name, processor in self.processors.items():
                        if processor.get('type') == 'image':
                            processed_file = processor['func'](file_info)
                            if not processed_file:
                                self.log_error(f"Image processing failed: {processor_name}")
                                return False
                            
                            # Validate processed file
                            for validator_name, validator in self.validators.items():
                                if validator.get('file_types', []) and 'image' in validator['file_types']:
                                    validation_result = validator['func'](processed_file)
                                    if not validation_result.get('valid', False):
                                        self.log_error(f"File validation failed: {validator_name}")
                                        return False
                            
                            # Transform file metadata
                            for transformer_name, transformer in self.transformers.items():
                                if transformer.get('applies_to') == 'metadata':
                                    transformed_metadata = transformer['func'](processed_file.get('metadata', {}))
                                    processed_file['metadata'] = transformed_metadata
                            
                            # Store in file system
                            file_id = self.generate_file_id()
                            self.files[file_id] = processed_file
                            
                            # Update database
                            if self.database:
                                try:
                                    self.database.execute("INSERT INTO files (id, user_id, metadata) VALUES (?, ?, ?)",
                                                        (file_id, user_data.get('id'), str(processed_file.get('metadata'))))
                                except Exception as e:
                                    self.log_error(f"Database insert failed: {e}")
                                    return False
        
        # User processing with complex business logic
        processed_user_data = {}
        for field, value in user_data.items():
            if field in self.config.get('user_fields', []):
                # Apply field transformations
                transformed_value = value
                for transform_rule in self.config.get('field_transforms', {}).get(field, []):
                    if transform_rule['type'] == 'normalize':
                        if isinstance(transformed_value, str):
                            transformed_value = transformed_value.strip().lower()
                    elif transform_rule['type'] == 'encrypt':
                        if field in self.config.get('encrypted_fields', []):
                            transformed_value = self.encrypt_value(transformed_value)
                
                # Validate transformed value
                field_validators = self.config.get('field_validators', {}).get(field, [])
                for validator_config in field_validators:
                    if not self.validate_field_value(transformed_value, validator_config):
                        self.log_error(f"Field validation failed: {field}")
                        return False
                
                processed_user_data[field] = transformed_value
        
        # Create user in system
        user_id = self.generate_user_id()
        self.users[user_id] = processed_user_data
        
        # Database operations
        if self.database:
            try:
                self.database.execute("INSERT INTO users (id, data) VALUES (?, ?)",
                                    (user_id, str(processed_user_data)))
                self.database.commit()
            except Exception as e:
                self.log_error(f"User creation failed: {e}")
                del self.users[user_id]
                return False
        
        # Update caches
        self.cache[f"user_{user_id}"] = processed_user_data
        self.cache['user_count'] = len(self.users)
        
        # Send notifications
        for handler_name, handler in self.handlers.items():
            if handler.get('trigger') == 'user_created':
                try:
                    handler['func'](user_id, processed_user_data)
                except Exception as e:
                    self.log_error(f"Handler failed: {handler_name}, {e}")
        
        # Log success
        self.log_info(f"User created successfully: {user_id}")
        return True
    
    def log_error(self, message):
        """Log error message."""
        if self.logger:
            self.logger.error(message)
        else:
            print(f"ERROR: {message}")
    
    def log_info(self, message):
        """Log info message."""
        if self.logger:
            self.logger.info(message)
        else:
            print(f"INFO: {message}")
    
    def generate_user_id(self):
        """Generate user ID."""
        return f"user_{len(self.users) + 1}"
    
    def generate_file_id(self):
        """Generate file ID."""
        return f"file_{len(self.files) + 1}"
    
    def encrypt_value(self, value):
        """Dummy encryption."""
        return f"encrypted_{value}"
    
    def validate_field_value(self, value, validator_config):
        """Dummy field validation."""
        return True
''',

        "spaghetti_code.py": '''"""Spaghetti code with poor structure."""

x = 0
y = 0
z = 0
data = []
cache = {}
results = []

def process_data():
    global x, y, z, data, cache, results
    if len(data) > 0:
        for i in range(len(data)):
            if data[i]:
                x += 1
                if data[i].get('type') == 'A':
                    y += 1
                    for j in range(len(data[i].get('items', []))):
                        if data[i]['items'][j]:
                            z += 1
                            process_item(data[i]['items'][j], i, j)
                elif data[i].get('type') == 'B':
                    y += 2
                    handle_type_b(data[i], i)
                else:
                    y += 3
                    handle_other_type(data[i], i)
            else:
                x -= 1

def process_item(item, parent_idx, item_idx):
    global cache, results
    key = f"{parent_idx}_{item_idx}"
    if key not in cache:
        if item.get('active'):
            processed = transform_item(item)
            if processed:
                cache[key] = processed
                results.append(processed)
                update_counters(processed)
            else:
                handle_failed_item(item, parent_idx, item_idx)
        else:
                            skip_inactive_item(item, parent_idx, item_idx)
    else:
        results.append(cache[key])

def handle_type_b(item, idx):
    global z
    if item.get('special'):
        z *= 2
        for sub_item in item.get('sub_items', []):
            if sub_item.get('priority', 0) > 5:
                process_special_item(sub_item, idx)
    else:
        z += 5

def handle_other_type(item, idx):
    global x, y, z
    x += item.get('value', 0)
    y += item.get('weight', 0)
    z += item.get('score', 0)

def transform_item(item):
    if not item:
        return None
    result = {}
    for key, value in item.items():
        if key.startswith('data_'):
            result[key[5:]] = value * 2
        elif key == 'name':
            result['title'] = value.upper()
        elif key == 'active':
            result['enabled'] = value
    return result if result else None

def update_counters(processed_item):
    global x, y, z
    if processed_item.get('enabled'):
        x += 10
    if 'title' in processed_item:
        y += len(processed_item['title'])
    z += sum(v for v in processed_item.values() if isinstance(v, (int, float)))

def handle_failed_item(item, parent_idx, item_idx):
    print(f"Failed to process item at {parent_idx}:{item_idx}")

def skip_inactive_item(item, parent_idx, item_idx):
    print(f"Skipped inactive item at {parent_idx}:{item_idx}")

def process_special_item(item, parent_idx):
    global cache
    key = f"special_{parent_idx}_{item.get('id', 0)}"
    cache[key] = item
''',

        "copy_paste_nightmare.py": '''"""Code with massive duplication."""

def process_user_type_a(user_data):
    """Process type A users."""
    if not user_data:
        return None
    
    # Validation
    if 'name' not in user_data:
        return {'error': 'Name required'}
    if 'email' not in user_data:
        return {'error': 'Email required'}
    if '@' not in user_data['email']:
        return {'error': 'Invalid email'}
    
    # Processing
    processed_data = {}
    processed_data['name'] = user_data['name'].strip().title()
    processed_data['email'] = user_data['email'].lower()
    processed_data['type'] = 'A'
    processed_data['created'] = 'today'
    processed_data['status'] = 'active'
    
    # Special processing for type A
    if user_data.get('premium', False):
        processed_data['level'] = 'premium'
    else:
        processed_data['level'] = 'basic'
    
    return processed_data

def process_user_type_b(user_data):
    """Process type B users."""
    if not user_data:
        return None
    
    # Validation
    if 'name' not in user_data:
        return {'error': 'Name required'}
    if 'email' not in user_data:
        return {'error': 'Email required'}
    if '@' not in user_data['email']:
        return {'error': 'Invalid email'}
    
    # Processing
    processed_data = {}
    processed_data['name'] = user_data['name'].strip().title()
    processed_data['email'] = user_data['email'].lower()
    processed_data['type'] = 'B'
    processed_data['created'] = 'today'
    processed_data['status'] = 'active'
    
    # Special processing for type B
    if user_data.get('business', False):
        processed_data['level'] = 'business'
    else:
        processed_data['level'] = 'personal'
    
    return processed_data

def process_user_type_c(user_data):
    """Process type C users."""
    if not user_data:
        return None
    
    # Validation
    if 'name' not in user_data:
        return {'error': 'Name required'}
    if 'email' not in user_data:
        return {'error': 'Email required'}
    if '@' not in user_data['email']:
        return {'error': 'Invalid email'}
    
    # Processing
    processed_data = {}
    processed_data['name'] = user_data['name'].strip().title()
    processed_data['email'] = user_data['email'].lower()
    processed_data['type'] = 'C'
    processed_data['created'] = 'today'
    processed_data['status'] = 'active'
    
    # Special processing for type C
    if user_data.get('enterprise', False):
        processed_data['level'] = 'enterprise'
    else:
        processed_data['level'] = 'standard'
    
    return processed_data

def validate_user_type_a(user_data):
    """Validate type A user data."""
    errors = []
    if not user_data.get('name'):
        errors.append('Name is required')
    if not user_data.get('email'):
        errors.append('Email is required')
    if user_data.get('email') and '@' not in user_data['email']:
        errors.append('Invalid email format')
    if user_data.get('age') and user_data['age'] < 18:
        errors.append('Must be 18 or older')
    return errors

def validate_user_type_b(user_data):
    """Validate type B user data."""
    errors = []
    if not user_data.get('name'):
        errors.append('Name is required')
    if not user_data.get('email'):
        errors.append('Email is required')
    if user_data.get('email') and '@' not in user_data['email']:
        errors.append('Invalid email format')
    if user_data.get('age') and user_data['age'] < 21:
        errors.append('Must be 21 or older')
    return errors

def validate_user_type_c(user_data):
    """Validate type C user data."""
    errors = []
    if not user_data.get('name'):
        errors.append('Name is required')
    if not user_data.get('email'):
        errors.append('Email is required')
    if user_data.get('email') and '@' not in user_data['email']:
        errors.append('Invalid email format')
    if user_data.get('age') and user_data['age'] < 25:
        errors.append('Must be 25 or older')
    return errors
''',

        "variable_soup.py": '''"""Code with poor variable names and structure."""

def calc(a, b, c, d, e, f, g, h, i, j):
    """Calculate something with unclear variables."""
    x = a + b
    y = c * d
    z = e / f if f != 0 else 0
    w = g - h
    v = i ** j
    
    result1 = x * y
    result2 = z + w
    result3 = v - result1
    final = result2 + result3
    
    if final > 100:
        return final * 0.8
    elif final > 50:
        return final * 0.9
    else:
        return final

def process(data1, data2, data3):
    """Process data with meaningless names."""
    temp1 = []
    temp2 = {}
    temp3 = 0
    
    for item in data1:
        if item:
            temp4 = item.get('val', 0)
            temp5 = item.get('num', 1)
            temp6 = temp4 * temp5
            temp1.append(temp6)
            temp3 += temp6
    
    for key, value in data2.items():
        temp7 = value.get('amt', 0)
        temp8 = value.get('cnt', 0)
        temp9 = temp7 / temp8 if temp8 != 0 else 0
        temp2[key] = temp9
    
    temp10 = sum(temp2.values())
    temp11 = temp3 + temp10
    
    for thing in data3:
        temp12 = thing.get('x', 0)
        temp13 = thing.get('y', 0)
        temp14 = temp12 + temp13
        temp11 += temp14
    
    return temp11

# Global variables everywhere
counter = 0
items = []
cache = {}
state = "unknown"
mode = 1
flag = True
data = None

def do_stuff():
    global counter, items, cache, state, mode, flag, data
    counter += 1
    if flag:
        for i in range(mode):
            items.append(i * counter)
            cache[i] = items[-1]
    else:
        items.clear()
        cache.clear()
    
    if state == "processing":
        data = sum(items) if items else 0
    elif state == "calculating":
        data = max(items) if items else 0
    else:
        data = len(items)
    
    return data
''',
    }
    
    for filename, content in bad_examples.items():
        file_path = output_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    logger.info(f"Created {len(bad_examples)} bad code examples")


def main():
    """Main function to generate sample data"""
    
    # Create directory structure
    data_dir = Path("data/sample_code")
    good_dir = data_dir / "good_examples"
    bad_dir = data_dir / "bad_examples"
    
    # Create directories
    good_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Creating sample data in: {data_dir}")
    
    # Generate examples
    create_good_examples(good_dir)
    create_bad_examples(bad_dir)
    
    # Create a README
    readme_content = '''# Sample Code Data for Training

This directory contains sample code examples for training the complexity analysis model.

## Structure

- `good_examples/`: Contains examples of clean, well-structured code (low complexity)
- `bad_examples/`: Contains examples of complex, poorly structured code (high complexity)

## Usage

These files are used by the training script (`scripts/train_model.py`) to:
1. Extract features from code samples
2. Train a machine learning model to predict code complexity
3. Evaluate model performance

## Adding New Examples

To improve the model, add more `.py` files to either directory:
- Put clean, readable code in `good_examples/`
- Put complex, hard-to-maintain code in `bad_examples/`

The training script will automatically detect and use all `.py` files in these directories.
'''
    
    readme_path = data_dir / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    logger.info("✅ Sample data generation completed!")
    logger.info(f"Good examples: {len(list(good_dir.glob('*.py')))}")
    logger.info(f"Bad examples: {len(list(bad_dir.glob('*.py')))}")
    logger.info(f"Total files: {len(list(data_dir.rglob('*.py')))}")


if __name__ == "__main__":
    main()
