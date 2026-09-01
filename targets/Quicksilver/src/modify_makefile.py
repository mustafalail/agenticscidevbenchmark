import re

with open('Makefile', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    # Comment out any line that sets these variables
    if re.match(r'^(CXX|CXXFLAGS|CPPFLAGS|LDFLAGS|OPTFLAGS|OPENMP_FLAGS|OPENMP_LDFLAGS)\s*=', line):
        new_lines.append('#' + line)
    else:
        new_lines.append(line)

# Now we need to find the MacBook section and uncomment/modify it.
# Based on the previous grep, the MacBook section is around line 130-140.
# Let's just find the markers.
for i in range(len(new_lines)):
    if "This works on a Macbook" in new_lines[i]:
        # We found the MacBook section. Let's set the variables after it.
        # We'll just insert them right after the section header.
        mac_config = [
            "OPENMP_FLAGS = -DHAVE_OPENMP -Xpreprocessor -fopenmp\n",
            "OPENMP_LDFLAGS = -lomp\n",
            "OPTFLAGS = -g -O2\n",
            "CXX = g++\n",
            "CXXFLAGS = -std=c++11 $(OPTFLAGS) -Wpedantic\n",
            "CPPFLAGS = $(OPENMP_FLAGS)\n",
            "LDFLAGS = $(OPENMP_LDFLAGS)\n",
        ]
        # Insert mac_config after the # This works on a Macbook line
        # To avoid duplicating, let's just replace the following lines if they match.
        # But it's easier to just insert them and comment out the existing ones.
        new_lines.insert(i + 1, "\n# Mac config inserted here\n")
        for config_line in mac_config:
            new_lines.insert(i + 2, config_line)
            i += 1
        break

with open('Makefile', 'w') as f:
    f.writelines(new_lines)
