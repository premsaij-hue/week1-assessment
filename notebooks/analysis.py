#!/usr/bin/env python
# coding: utf-8

# In[1]:


# City Data Analysis

## Introduction

This project analyzes city names using Python.

## Objectives

- Read city data
- Count total cities
- Find Chennai occurrences
- Display analysis results


# # City Data Analysis
# 
# ## Introduction
# 
# This project analyzes city names using Python.
# 
# ## Objectives
# 
# - Read city data
# - Count total cities
# - Find Chennai occurrences
# - Display analysis results

# 

# In[2]:


from pathlib import Path

file = Path("week1-assessment/data/cities.txt")

if not file.exists():
    file = Path("../data/cities.txt")

cities = file.read_text().splitlines()

print("City Names:", cities)


# In[3]:


print("Total Cities:", len(cities))
print("Chennai Count:", cities.count("Chennai"))


# In[4]:


get_ipython().run_line_magic('timeit', 'len(cities)')


# In[ ]:




